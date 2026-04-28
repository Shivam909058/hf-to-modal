"""Step 3: Deploy to Modal.

Shells out to `modal deploy` and `modal run` against the user's account (via
env vars set by the CLI) and parses results out of stdout. Subprocess output
is streamed to the terminal in real time so the user sees Modal's image
build / weight download / GPU allocation progress live, not after a long
silent wait.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


# Modal prints lines like:
#   ├── 🔨 Created web endpoint => https://USER--APP-CLASS-METHOD.modal.run
URL_RE = re.compile(r"https://[A-Za-z0-9._-]+\.modal\.run\S*")


@dataclass
class DeployResult:
    endpoint_url: str
    raw_output: str


@dataclass
class ValidateResult:
    ok: bool
    raw_output: str
    error: str | None = None


@dataclass
class LiveCheckResult:
    ok: bool
    status_code: int | None
    body_excerpt: str
    error: str | None = None


def _scrub(s: str) -> str:
    # remove ANSI color codes and box-drawing artifacts that show up in modal CLI output
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _run_streaming(
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout: int,
    *,
    prefix: str = "",
) -> tuple[int, str]:
    """Run a subprocess streaming stdout/stderr to the terminal while accumulating it.

    Returns (returncode, full_output). Output is also written to sys.stdout in
    real time so the user sees Modal's progress as it happens.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,  # line-buffered
    )
    chunks: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            if prefix:
                sys.stdout.write(prefix + line)
            else:
                sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    return proc.returncode, "".join(chunks)


def validate(app_path: Path, env: dict[str, str] | None = None, timeout: int = 1800) -> ValidateResult:
    """Run `modal run app.py` to exercise the @app.local_entrypoint smoke test.

    Returns ok=True if the entrypoint printed "SMOKE_OK" and exit code is 0.
    The codegen prompt requires that sentinel; if it's missing we still trust
    a clean exit but warn.
    """
    full_env = os.environ.copy()
    if env:
        full_env.update(env)

    abs_path = Path(app_path).resolve()
    rc, raw = _run_streaming(
        ["modal", "run", str(abs_path)],
        cwd=str(abs_path.parent),
        env=full_env,
        timeout=timeout,
        prefix="  │ ",
    )
    output = _scrub(raw)
    if rc != 0:
        return ValidateResult(ok=False, raw_output=output, error=output[-2000:])
    if "SMOKE_OK" not in output:
        # Treat missing sentinel as a soft failure — better than deploying broken code.
        return ValidateResult(
            ok=False,
            raw_output=output,
            error="`modal run` exited 0 but did not print SMOKE_OK. Smoke test may have been skipped.",
        )
    return ValidateResult(ok=True, raw_output=output)


def deploy(app_path: Path, env: dict[str, str] | None = None, timeout: int = 1800) -> DeployResult:
    """Run `modal deploy` and return the public endpoint URL.

    `env` should include MODAL_TOKEN_ID and MODAL_TOKEN_SECRET. The function
    inherits the parent env and overlays whatever is passed in.
    """
    full_env = os.environ.copy()
    if env:
        full_env.update(env)

    abs_path = Path(app_path).resolve()
    rc, raw = _run_streaming(
        ["modal", "deploy", str(abs_path)],
        cwd=str(abs_path.parent),
        env=full_env,
        timeout=timeout,
        prefix="  │ ",
    )
    output = _scrub(raw)

    if rc != 0:
        raise RuntimeError(f"`modal deploy` failed (exit {rc}):\n{output}")

    matches = URL_RE.findall(output)
    if not matches:
        raise RuntimeError(
            "Deploy succeeded but no .modal.run URL was found in the output. "
            f"Raw output:\n{output}"
        )

    # Prefer the longest URL — that's typically the per-endpoint route, not
    # the bare app URL.
    endpoint = max(matches, key=len)
    return DeployResult(endpoint_url=endpoint, raw_output=output)


def live_check(endpoint_url: str, payload: dict, *, timeout: float = 180.0) -> LiveCheckResult:
    """POST a small payload to the live endpoint and verify it responds.

    `modal run` only exercises the local_entrypoint — it doesn't test the
    actual HTTP path. This catches three real-world failure classes that
    landed in production during early testing:
      - 405 Method Not Allowed (handler wired to wrong path / wrong verb)
      - CORS misconfig (preflight returns 4xx)
      - Endpoint returns HTML / non-JSON when frontend expects JSON

    The first request to a freshly-deployed Modal app is also the cold-start
    request, which can take 30-120s as the GPU spins up — hence the long
    default timeout.
    """
    try:
        import httpx
    except ImportError:
        return LiveCheckResult(ok=True, status_code=None, body_excerpt="",
                               error="httpx not installed; skipping live check")

    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(endpoint_url, json=payload)
        body = (r.text or "")[:500]
        if r.status_code >= 400:
            return LiveCheckResult(
                ok=False,
                status_code=r.status_code,
                body_excerpt=body,
                error=f"HTTP {r.status_code} from POST {endpoint_url}\nbody: {body}",
            )
        # Make sure it's JSON-ish (the frontend templates parse JSON)
        ctype = r.headers.get("content-type", "").lower()
        if "json" not in ctype and "event-stream" not in ctype:
            return LiveCheckResult(
                ok=False,
                status_code=r.status_code,
                body_excerpt=body,
                error=f"unexpected content-type `{ctype}` (expected JSON or SSE)\nbody: {body}",
            )
        return LiveCheckResult(ok=True, status_code=r.status_code, body_excerpt=body)
    except httpx.TimeoutException:
        return LiveCheckResult(
            ok=False,
            status_code=None,
            body_excerpt="",
            error=f"timeout after {timeout}s — cold start may be slow, or the model is hung",
        )
    except Exception as e:
        return LiveCheckResult(
            ok=False,
            status_code=None,
            body_excerpt="",
            error=f"{type(e).__name__}: {e}",
        )


def smoke_payload_for(pipeline_tag: str | None) -> dict:
    """Return a minimal request body appropriate for the model's modality."""
    pt = (pipeline_tag or "").lower()
    if pt in {"text-generation", "conversational", "text2text-generation"}:
        return {"prompt": "Hello", "max_tokens": 8, "max_new_tokens": 8, "do_sample": False}
    if pt == "text-to-image":
        return {"prompt": "a red apple", "num_inference_steps": 1, "guidance_scale": 0.0}
    if pt == "image-to-image":
        return {"prompt": "make it blue", "image_b64": "", "num_inference_steps": 1}
    if pt == "text-to-speech":
        return {"text": "Hello world."}
    if pt in {"automatic-speech-recognition", "audio-to-audio"}:
        return {"audio_b64": "", "mime": "audio/wav"}
    if pt == "text-to-video":
        return {"prompt": "a wave", "num_frames": 4, "num_inference_steps": 1}
    return {"prompt": "Hello"}
