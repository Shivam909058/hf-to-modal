"""CLI entry point — paste a HuggingFace link, get a live demo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anyio
import click
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from .analyzer import analyze
from .backend_codegen import (
    fix_backend_after_live_check,
    generate_backend,
    validate_and_fix_backend,
)
from .banner import print_banner
from .deployer import deploy, live_check, smoke_payload_for
from .frontend_codegen import generate_frontend


console = Console()


def _step(n: int, title: str) -> None:
    console.print(Rule(f"[bold cyan]Step {n}/5[/]  {title}"))


def _read_modal_toml() -> tuple[str | None, str | None]:
    """Try to read tokens from ~/.modal.toml (the Modal CLI's config file).

    Returns (token_id, token_secret) or (None, None) if the file is missing or
    doesn't have an active profile.
    """
    path = Path.home() / ".modal.toml"
    if not path.exists():
        return None, None
    try:
        try:
            import tomllib  # py3.11+
        except ImportError:
            import tomli as tomllib  # type: ignore
        data = tomllib.loads(path.read_text())
    except Exception:
        return None, None
    # The active profile has `active = true` set.
    for profile in data.values():
        if isinstance(profile, dict) and profile.get("active"):
            return profile.get("token_id"), profile.get("token_secret")
    # Fall back to the first profile that has tokens.
    for profile in data.values():
        if isinstance(profile, dict) and profile.get("token_id"):
            return profile.get("token_id"), profile.get("token_secret")
    return None, None


def _split_modal_key(combined: str) -> tuple[str, str]:
    """Accept Modal key as `<token_id>:<token_secret>` (one CLI arg, two values).

    This lets the user pass everything in a single `--modal-key` instead of two flags.
    """
    if ":" not in combined:
        raise click.BadParameter(
            "expected `--modal-key <token_id>:<token_secret>` "
            "(your Modal token ID and secret joined by a colon)"
        )
    tid, tsec = combined.split(":", 1)
    tid, tsec = tid.strip(), tsec.strip()
    if not tid or not tsec:
        raise click.BadParameter("both halves of the modal key must be non-empty")
    return tid, tsec


def _resolve_modal_creds(
    token_id: str | None,
    token_secret: str | None,
    combined_key: str | None,
) -> tuple[str, str]:
    """Resolve Modal creds in priority order:
    --modal-key  →  --modal-token-id/--modal-token-secret  →  env vars  →
    ~/.modal.toml  →  interactive prompt.

    The whole point of this CLI is that the user only has to supply HF link + Modal key —
    so we never just bail; we ask.
    """
    if combined_key:
        return _split_modal_key(combined_key)
    if token_id and token_secret:
        return token_id, token_secret

    toml_id, toml_secret = _read_modal_toml()
    token_id = token_id or toml_id
    token_secret = token_secret or toml_secret
    if token_id and token_secret:
        console.print("[dim]Using Modal credentials from ~/.modal.toml[/]")
        return token_id, token_secret

    console.print(
        "[yellow]Modal credentials not found.[/] Get them at "
        "[link]https://modal.com/settings/tokens[/]"
    )
    combined = click.prompt(
        "Modal API key (format: ak-...:as-...)", type=str, hide_input=True
    ).strip()
    return _split_modal_key(combined)


async def _run(
    hf_link: str,
    workdir: Path,
    modal_env: dict[str, str],
    skip_frontend: bool,
    custom_ui: bool,
) -> None:
    workdir.mkdir(parents=True, exist_ok=True)

    _step(1, "Analyzing HuggingFace repo")
    with console.status("Pulling repo metadata + reasoning…", spinner="dots"):
        analysis = await analyze(hf_link)
    (workdir / "analysis.json").write_text(analysis.to_json())
    console.print(
        Panel.fit(
            f"[bold]{analysis.model_id}[/]\n"
            f"task: {analysis.pipeline_tag}   loader hint: {analysis.library_name}\n"
            f"size: {analysis.total_size_mb} MB   gpu: {analysis.recommended_gpu}\n"
            f"lora: {analysis.is_lora}   trust_remote_code: {analysis.trust_remote_code}\n"
            + (f"base_model: {analysis.base_model}\n" if analysis.base_model else "")
            + f"\n{analysis.llm_summary}",
            title="Analysis",
            border_style="cyan",
        )
    )
    if analysis.notes:
        console.print("[yellow]Notes:[/]")
        for n in analysis.notes:
            console.print(f"  • {n}")

    _step(2, "Generating Modal backend (app.py)")
    with console.status("Codegen LLM querying Modal docs…", spinner="dots"):
        backend_path = await generate_backend(analysis, workdir)
    console.print(f"[green]✓[/] wrote [bold]{backend_path}[/]")

    _step(3, "Validating with `modal run` (smoke test)")
    console.print(
        "[dim]Running the model once on Modal — image build + weights download + "
        "smoke inference. First time can take 5-15 min on big models.[/]"
    )
    validation = await validate_and_fix_backend(analysis, backend_path, modal_env)
    if not validation.ok:
        console.print(
            f"[red]✗ smoke test failed after retries.[/]\n"
            f"app.py is at [bold]{backend_path}[/]; last error:\n[dim]{validation.error}[/]"
        )
        raise RuntimeError("Backend failed `modal run` validation. Aborting before deploy.")
    console.print("[green]✓[/] smoke test passed (SMOKE_OK)")

    _step(4, "Deploying to Modal cloud")
    console.print("[dim]Reusing the cached image — should be quick.[/]")
    result = deploy(backend_path, env=modal_env)
    console.print(f"[green]✓[/] backend live at [bold]{result.endpoint_url}[/]")

    # Live HTTP smoke test — catches CORS / 405 / wrong-shape bugs that
    # `modal run` cannot see (it only exercises the @local_entrypoint).
    payload = smoke_payload_for(analysis.pipeline_tag)
    console.print(
        "[dim]Pinging the live endpoint with a smoke payload "
        "(first request is the cold start; can take 30-120s)…[/]"
    )
    live = live_check(result.endpoint_url, payload, timeout=180.0)
    if live.ok:
        console.print(
            f"[green]✓[/] live endpoint responded "
            f"({live.status_code}, {len(live.body_excerpt)}-byte body)"
        )
    else:
        console.print(
            f"[yellow]⚠ live endpoint check failed:[/] {live.error}\n"
            f"[dim]Asking codegen to fix it and re-deploy…[/]"
        )
        repaired = await fix_backend_after_live_check(
            analysis, backend_path, modal_env,
            live_error=live.error or "(no error text)",
            endpoint_url=result.endpoint_url,
        )
        if repaired is not None:
            result = repaired
            console.print(
                f"[green]✓[/] live endpoint repaired and responding at "
                f"[bold]{result.endpoint_url}[/]"
            )
        else:
            console.print(
                f"[yellow]⚠ Auto-repair gave up after retries.[/] The backend is "
                f"deployed but the live HTTP path may be wrong. Frontend will still "
                f"be generated; you can debug at {backend_path} and `modal deploy` again."
            )

    if skip_frontend:
        console.print("[yellow]Skipping frontend (--no-frontend).[/]")
        console.print(Panel.fit(result.endpoint_url, title="Backend endpoint", border_style="green"))
        return

    _step(5, "Generating frontend UI")
    backend_code = backend_path.read_text()
    status_msg = "Authoring custom UI…" if custom_ui else "Customizing template…"
    with console.status(status_msg, spinner="dots"):
        html_path, frontend_app_path = await generate_frontend(
            analysis,
            result.endpoint_url,
            workdir,
            custom_ui=custom_ui,
            backend_code=backend_code,
        )
    console.print(f"[green]✓[/] wrote [bold]{html_path}[/] and [bold]{frontend_app_path}[/]")

    console.print(Rule("[bold cyan]Deploying frontend[/]"))
    ui_result = deploy(frontend_app_path, env=modal_env)

    ui_url = ui_result.endpoint_url
    backend_url = result.endpoint_url
    console.print()
    console.print(
        Panel(
            f"\n[bold green]🚀  Your demo is live![/]\n\n"
            f"  [bold cyan]Open in browser:[/]\n"
            f"  [bold link={ui_url}]{ui_url}[/]\n\n"
            f"  [dim]Backend API (POST JSON to root):[/]\n"
            f"  [link={backend_url}]{backend_url}[/]\n\n"
            f"  [dim]Files: {workdir}/app.py · frontend.html · frontend_app.py[/]\n",
            title="[bold green]✓ Done[/]",
            border_style="green",
            padding=(0, 2),
        )
    )
    console.print()


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=(
        "\b\nQuick start:\n\n"
        "  hf-to-modal HF_LINK --hf hf_xxx --modal-key ak-xxx:as-xxx\n\n"
        "Or set creds once and just pass the link:\n\n"
        "  export HF_TOKEN=hf_xxx\n"
        "  modal token new                # writes ~/.modal.toml\n"
        "  hf-to-modal Qwen/Qwen2.5-7B-Instruct"
    ),
)
@click.argument("hf_link", required=True)
@click.option(
    "--modal-key",
    envvar="MODAL_API_KEY",
    metavar="ID:SECRET",
    help="Modal API key as `<token_id>:<token_secret>`. One arg, two values. "
    "Or set MODAL_API_KEY env var.",
)
@click.option(
    "--modal-token-id",
    envvar="MODAL_TOKEN_ID",
    help="Modal token ID. Alternative to --modal-key.",
)
@click.option(
    "--modal-token-secret",
    envvar="MODAL_TOKEN_SECRET",
    help="Modal token secret. Alternative to --modal-key.",
)
@click.option(
    "--hf",
    "--hf-token",
    "hf_token",
    envvar="HF_TOKEN",
    help="HuggingFace token (for gated/private repos + faster downloads). "
    "Or set HF_TOKEN env var.",
)
@click.option(
    "--workdir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path(".deploy"),
    help="Where to write generated app.py / frontend.html. Default: ./.deploy",
)
@click.option("--no-frontend", is_flag=True, help="Skip frontend generation/deploy.")
@click.option(
    "--custom-ui",
    is_flag=True,
    help="Force the LLM to author the UI from scratch instead of using a built-in template.",
)
@click.option("--no-banner", is_flag=True, help="Skip the ASCII banner.")
@click.option(
    "--palette",
    type=click.Choice(["cyberpunk", "sunset", "ocean", "matrix", "lava", "aurora"]),
    default="cyberpunk",
    help="Color palette for the banner.",
)
def main(
    hf_link: str,
    modal_key: str | None,
    modal_token_id: str | None,
    modal_token_secret: str | None,
    hf_token: str | None,
    workdir: Path,
    no_frontend: bool,
    custom_ui: bool,
    no_banner: bool,
    palette: str,
) -> None:
    """Paste a HuggingFace link, get a live interactive demo on Modal.

    HF_LINK can be a full URL or `org/model` shorthand.
    """
    if not no_banner:
        print_banner(console, palette=palette)

    modal_token_id, modal_token_secret = _resolve_modal_creds(
        modal_token_id, modal_token_secret, modal_key
    )

    modal_env = {
        "MODAL_TOKEN_ID": modal_token_id,
        "MODAL_TOKEN_SECRET": modal_token_secret,
    }
    if hf_token:
        modal_env["HF_TOKEN"] = hf_token
        os.environ["HF_TOKEN"] = hf_token

    workdir = workdir / hf_link.rstrip("/").split("/")[-1]

    try:
        anyio.run(_run, hf_link, workdir, modal_env, no_frontend, custom_ui)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]")
        sys.exit(130)
    except Exception as e:
        console.print(f"\n[red]Failed:[/] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
