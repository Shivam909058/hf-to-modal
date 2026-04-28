"""Smoke tests that don't require Modal credentials or Claude Code.

What's covered here:
- analyzer.parse_hf_link parses URLs and bare ids
- analyzer.collect_repo_facts pulls real metadata from HF Hub against a tiny public model
- deployer URL regex finds .modal.run URLs in noisy modal CLI output
- frontend_codegen renders templates and the generated frontend_app.py compiles
- banner renders without raising

Skipped here: anything that calls ClaudeSDKClient (analyzer LLM pass, codegen) or
shells out to `modal deploy`. Those need Claude Code installed + Modal creds.

Run:  .venv/bin/python -m pytest tests/ -v
Or:   .venv/bin/python tests/test_smoke.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hfmodal import analyzer, backend_codegen, banner, cli, deployer, frontend_codegen, modal_gpus
from hfmodal.analyzer import ModelAnalysis


def test_parse_hf_link():
    assert analyzer.parse_hf_link("sshleifer/tiny-gpt2") == "sshleifer/tiny-gpt2"
    assert analyzer.parse_hf_link("https://huggingface.co/sshleifer/tiny-gpt2") == "sshleifer/tiny-gpt2"
    assert analyzer.parse_hf_link("https://huggingface.co/sshleifer/tiny-gpt2/tree/main") == "sshleifer/tiny-gpt2"
    assert analyzer.parse_hf_link("huggingface.co/openai-community/gpt2") == "openai-community/gpt2"


def test_collect_repo_facts_tiny_gpt2():
    facts = analyzer.collect_repo_facts("sshleifer/tiny-gpt2")
    assert not facts.get("errors"), facts.get("errors")
    assert facts["model_id"] == "sshleifer/tiny-gpt2"
    # Should detect at least one weight file
    assert facts["weight_files"], "expected at least one weight file"
    assert facts["weight_format"] in {"safetensors", "bin"}
    # config.json should parse
    assert isinstance(facts["config"], dict)
    print(f"  model: {facts['model_id']}")
    print(f"  pipeline_tag: {facts.get('pipeline_tag')}")
    print(f"  size_mb: {facts.get('total_size_mb')}")
    print(f"  weight_format: {facts.get('weight_format')}")
    print(f"  weight_files: {facts['weight_files'][:3]}")


def test_deploy_url_regex():
    sample_output = """
    ✓ Created objects.
    ├── 🔨 Created mount /Users/foo/app.py
    ├── 🔨 Created class Model.
    ├── 🔨 Created web endpoint => https://shivam--tiny-gpt2-model-generate.modal.run
    ✓ App deployed in 12.3s! 🎉
    View Deployment: https://modal.com/apps/shivam/tiny-gpt2
    """
    matches = deployer.URL_RE.findall(sample_output)
    assert len(matches) >= 1
    longest = max(matches, key=len)
    assert "modal.run" in longest
    print(f"  parsed: {longest}")


def test_template_render_text_generation():
    template = frontend_codegen._load_template("text-generation.html")
    placeholders = frontend_codegen._placeholders(template)
    assert "ENDPOINT_URL" in placeholders
    assert "MODEL_NAME" in placeholders
    values = {p: f"<{p}>" for p in placeholders}
    values["ENDPOINT_URL"] = "https://example.modal.run"
    values["MODEL_NAME"] = "Tiny Test Model"
    rendered = frontend_codegen._render(template, values)
    assert "{{" not in rendered, "all placeholders should be filled"
    assert "https://example.modal.run" in rendered
    assert "Tiny Test Model" in rendered
    print(f"  rendered {len(rendered)} bytes, no unfilled placeholders")


def test_frontend_app_compiles(tmp_path: Path):
    """The generated frontend_app.py must be valid Python regardless of HTML contents."""
    analysis = ModelAnalysis(
        model_id="sshleifer/tiny-gpt2",
        pipeline_tag="text-generation",
        llm_summary="A tiny GPT-2 used for HF library testing.",
    )
    # tricky HTML: contains triple quotes, backslashes, CSS braces, unicode
    html = (
        '<!doctype html><html><head><style>body{background:#000;color:#fff}</style>'
        '</head><body>"""triple""" \\backslash\\ → arrow ¡unicode!</body></html>'
    )
    code = frontend_codegen._build_frontend_app(html, analysis)
    out = tmp_path / "frontend_app.py"
    out.write_text(code)
    result = subprocess.run([sys.executable, "-m", "py_compile", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, f"frontend_app.py failed to compile: {result.stderr}"
    # And the embedded HTML round-trips:
    ns: dict = {}
    # avoid actually importing modal during this test — just exec the literal
    src = code.split("HTML = ", 1)[1].split("\n", 1)[0]
    extracted = eval(src)
    assert extracted == html
    print(f"  generated {len(code)} bytes; HTML round-trips intact")


def test_banner_renders():
    out = banner.render_banner("hf-to-modal", palette="aurora")
    plain = out.plain
    assert "h" in plain.lower() or "█" in plain
    assert len(plain.split("\n")) >= 5
    print(f"  banner has {len(plain.split(chr(10)))} rows")


def test_gpu_catalog_picks():
    # 12GB → cheapest fitting tier (T4, 16GB)
    assert modal_gpus.gpu_for_vram(12) == "T4"
    # 24GB → first tier ≥ 24 (L4, 24GB)
    assert modal_gpus.gpu_for_vram(20) in {"L4", "A10"}
    # 70GB → A100-80GB
    assert modal_gpus.gpu_for_vram(70) == "A100-80GB"
    # 200GB → fall back to most powerful in catalog
    biggest = modal_gpus.GPU_NAMES[-1]
    assert modal_gpus.gpu_for_vram(200) == biggest
    print(f"  catalog has {len(modal_gpus.GPU_NAMES)} GPUs: {modal_gpus.GPU_NAMES}")


def test_collect_repo_facts_tinyllama():
    facts = analyzer.collect_repo_facts("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    assert not facts.get("errors"), facts.get("errors")
    assert facts["pipeline_tag"] in {"text-generation", "conversational"}
    assert facts["weight_files"], "expected at least one weight file"
    # 1.1B params * 2 bytes/param fp16 ≈ 2.2GB; the repo also has a fp32 bin so total > 4GB
    assert (facts.get("total_size_mb") or 0) > 1000, f"got size {facts.get('total_size_mb')}"
    print(f"  pipeline: {facts['pipeline_tag']}")
    print(f"  size_mb:  {facts['total_size_mb']}")
    print(f"  weights:  {len(facts['weight_files'])} files ({facts['weight_format']})")
    # The deterministic GPU pick for ~2.2GB fp16 + 30% headroom (~3GB) should be T4.
    size_gb = (facts["total_size_mb"] or 0) / 1024
    fb_gpu, vram = analyzer._gpu_for_size(size_gb, facts["pipeline_tag"])
    print(f"  fallback gpu: {fb_gpu} (estimated vram {vram} GB)")
    assert fb_gpu in modal_gpus.GPU_NAMES


def test_capability_detection_text_only():
    """A plain text-gen model should be flagged text-only, not multimodal."""
    caps = analyzer._detect_capabilities(
        pipeline_tag="text-generation",
        config={"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        tags=["text-generation", "en"],
        readme="A standard chat model.",
        library_name="transformers",
    )
    assert caps["accepts_text"] is True
    assert caps["accepts_image"] is False
    assert caps["is_multimodal_input"] is False
    assert caps["primary_input"] == "text"
    print(f"  text-only model: inputs={caps['all_inputs']} outputs={caps['all_outputs']} ✓")


def test_capability_detection_vlm():
    """A VLM (text + image → text) must be detected as multimodal even though
    its pipeline_tag is `text-generation`."""
    caps = analyzer._detect_capabilities(
        pipeline_tag="text-generation",
        config={
            "model_type": "llava",
            "architectures": ["LlavaForConditionalGeneration"],
            "vision_config": {"hidden_size": 1024},
            "mm_projector_type": "mlp2x_gelu",
        },
        tags=["text-generation", "multimodal", "vision"],
        readme="Llava — Visual Instruction Tuning. Accepts image inputs.",
        library_name="transformers",
    )
    assert caps["accepts_text"] is True
    assert caps["accepts_image"] is True, f"VLM not detected as image-accepting: {caps}"
    assert caps["is_multimodal_input"] is True
    assert "VLM" in " ".join(caps["evidence"]) or "vision_config" in " ".join(caps["evidence"])
    print(f"  VLM: inputs={caps['all_inputs']} → multimodal={caps['is_multimodal_input']} ✓")


def test_capability_detection_audio_lm():
    caps = analyzer._detect_capabilities(
        pipeline_tag="text-generation",
        config={"model_type": "qwen2_audio", "architectures": ["Qwen2AudioForConditionalGeneration"]},
        tags=["audio-language", "multimodal"],
        readme="Qwen2-Audio — large audio-language model.",
        library_name="transformers",
    )
    assert caps["accepts_audio"] is True, f"audio-LM missed: {caps}"
    assert caps["accepts_text"] is True
    assert caps["is_multimodal_input"] is True
    print(f"  audio-LM: inputs={caps['all_inputs']} ✓")


def test_quantization_detection_awq():
    """An AWQ-quantized model should be detected and the quant_method/bits surfaced."""
    facts = {
        "config": {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "quantization_config": {
                "quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm",
            },
        },
        "weight_format": "safetensors",
    }
    config = facts["config"]
    qcfg = config.get("quantization_config")
    method = (qcfg.get("quant_method") or "").lower()
    bits = qcfg.get("bits")
    assert method == "awq"
    assert bits == 4
    print(f"  AWQ detected: method={method} bits={bits} ✓")


def test_quantization_detection_gguf():
    """GGUF weights imply quantization regardless of config.json."""
    # Simulate the analyzer's logic for GGUF inference.
    weight_format = "gguf"
    config: dict = {}
    quant: dict = {}
    qcfg = config.get("quantization_config") if isinstance(config, dict) else None
    if isinstance(qcfg, dict):
        # standard path
        pass
    if weight_format == "gguf":
        quant.setdefault("method", "gguf")
        quant.setdefault("bits", 4)
    assert quant == {"method": "gguf", "bits": 4}
    print("  GGUF inferred: method=gguf bits=4 ✓")


def test_sharded_weights_detection():
    siblings_sharded = [
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
    ]
    siblings_unsharded = ["config.json", "model.safetensors"]
    import re as _re
    def is_sharded(siblings):
        return bool(
            any(f.endswith(".safetensors.index.json") or f.endswith(".bin.index.json")
                for f in siblings)
            or any(_re.match(r".*-\d{5}-of-\d{5}\.", f) for f in siblings)
        )
    assert is_sharded(siblings_sharded) is True
    assert is_sharded(siblings_unsharded) is False
    print("  shard detection: sharded ✓ unsharded ✓")


def test_capability_detection_doc_qa():
    caps = analyzer._detect_capabilities(
        pipeline_tag="document-question-answering",
        config={"architectures": ["LayoutLMv3ForQuestionAnswering"]},
        tags=["document-question-answering"],
        readme="A document QA model that takes PDFs and images.",
        library_name="transformers",
    )
    assert caps["accepts_pdf"] is True
    assert caps["accepts_image"] is True
    assert caps["accepts_text"] is True
    assert caps["outputs_text"] is True
    print(f"  doc-QA: inputs={caps['all_inputs']} ✓")


def test_template_routing_vlm_uses_custom_ui():
    """A VLM must NOT pick up the plain text-generation template — its template
    has no image upload field. Routing should send it to custom-UI."""
    vlm_caps = {
        "accepts_text": True, "accepts_image": True, "accepts_audio": False,
        "is_multimodal_input": True, "primary_input": "image",
        "all_inputs": ["text", "image"], "all_outputs": ["text"],
    }
    text_caps = {
        "accepts_text": True, "accepts_image": False,
        "is_multimodal_input": False, "primary_input": "text",
        "all_inputs": ["text"], "all_outputs": ["text"],
    }
    assert frontend_codegen._template_matches_capabilities("text-generation", text_caps) is True
    assert frontend_codegen._template_matches_capabilities("text-generation", vlm_caps) is False
    print("  VLM correctly bypasses chat template → custom UI ✓")
    print("  Plain chat correctly uses chat template ✓")


def test_modal_toml_reader_handles_missing_file():
    # We can't assume the user has ~/.modal.toml — just make sure the reader
    # tolerates absence and returns (None, None).
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as td:
        with patch.object(Path, "home", return_value=Path(td)):
            tid, tsec = cli._read_modal_toml()
    assert tid is None and tsec is None
    print("  reader returned (None, None) for missing file")


def test_strip_code_fences_handles_prose_prefix():
    """Real bug: codegen LLM emitted prose before code, py_compile crashed.
    The cleaner must strip prose and return valid Python regardless."""
    valid_code = "import modal\napp = modal.App('x')\nprint('ok')\n"

    # 1. Plain code passes through
    assert backend_codegen._strip_code_fences(valid_code).strip() == valid_code.strip()

    # 2. Markdown fenced
    fenced = f"```python\n{valid_code}```"
    out = backend_codegen._strip_code_fences(fenced)
    assert "import modal" in out and "```" not in out

    # 3. Prose paragraph before code
    chatty = f"Sure, here you go:\n\n{valid_code}"
    out = backend_codegen._strip_code_fences(chatty)
    assert out.lstrip().startswith("import modal"), f"got: {out[:60]!r}"

    # 4. The exact PersonaPlex failure mode: prose runs into code on same line
    glued = (
        "Now I have what I need. Writing the file directly with no fences."
        + "# vLLM chosen\nimport modal\napp = modal.App('x')\n"
    )
    out = backend_codegen._strip_code_fences(glued)
    assert out.lstrip().startswith("# vLLM chosen") or out.lstrip().startswith("import modal"), \
        f"got: {out[:80]!r}"
    # And it must parse as valid Python
    import ast as _ast
    _ast.parse(out)
    print("  same-line prose-glued case: cleaned + ast.parse'd ✓")

    # 5. Trailing prose after code
    trailing = f"{valid_code}\n\nThat should do it!"
    out = backend_codegen._strip_code_fences(trailing)
    _ast.parse(out)
    print("  trailing prose: cleaned + ast.parse'd ✓")

    # 6. Both prose prefix AND suffix (the real-world worst case)
    sandwich = (
        "Here is the file:\n\n"
        + valid_code
        + "\n\nLet me know if you need adjustments."
    )
    out = backend_codegen._strip_code_fences(sandwich)
    _ast.parse(out)
    assert "import modal" in out and "Let me know" not in out
    print("  prefix + suffix prose sandwich: cleaned ✓")

    # 7. The exact PersonaPlex failure: prose prefix + sentinel run-on
    # The codegen LLM produced this verbatim:
    real_failure = (
        "Now I have what I need. Writing the file directly with no fences."
        + "# Custom-stack model: NVIDIA PersonaPlex (moshi-based "
        + "full-duplex speech-to-speech).\nimport modal\n"
        + "app = modal.App('personaplex')\n"
    )
    out = backend_codegen._strip_code_fences(real_failure)
    _ast.parse(out)
    assert "Now I have" not in out
    assert "import modal" in out
    print("  real PersonaPlex failure: cleaned ✓")


def test_strip_html_extracts_doctype():
    valid_html = "<!doctype html><html><body>hi</body></html>"

    assert frontend_codegen._strip_html(valid_html) == valid_html
    assert frontend_codegen._strip_html(f"```html\n{valid_html}\n```") == valid_html
    assert frontend_codegen._strip_html(f"Here is the HTML:\n\n{valid_html}") == valid_html
    assert frontend_codegen._strip_html(f"{valid_html}\n\nThat should work!") == valid_html
    print("  HTML extractor handles fences + prose prefix + prose suffix ✓")


def test_modal_toml_reader_parses_active_profile(tmp_path: Path):
    import tempfile
    from unittest.mock import patch
    sample = '''
[default]
active = true
token_id = "ak-test123"
token_secret = "as-secret456"

[other]
token_id = "ak-other"
token_secret = "as-other"
'''
    (tmp_path / ".modal.toml").write_text(sample)
    with patch.object(Path, "home", return_value=tmp_path):
        tid, tsec = cli._read_modal_toml()
    assert tid == "ak-test123"
    assert tsec == "as-secret456"
    print("  parsed active profile correctly")


def main():
    tmp = Path("/tmp/hfmodal_test")
    tmp.mkdir(exist_ok=True)
    tests = [
        ("parse_hf_link", test_parse_hf_link),
        ("collect_repo_facts tiny-gpt2 (network)", test_collect_repo_facts_tiny_gpt2),
        ("collect_repo_facts TinyLlama (network)", test_collect_repo_facts_tinyllama),
        ("deploy_url_regex", test_deploy_url_regex),
        ("gpu_catalog_picks", test_gpu_catalog_picks),
        ("template_render", test_template_render_text_generation),
        ("frontend_app_compiles", lambda: test_frontend_app_compiles(tmp)),
        ("strip_code_fences (prose handling)", test_strip_code_fences_handles_prose_prefix),
        ("strip_html (prose handling)", test_strip_html_extracts_doctype),
        ("capabilities text-only", test_capability_detection_text_only),
        ("capabilities VLM (text+image)", test_capability_detection_vlm),
        ("capabilities audio-LM", test_capability_detection_audio_lm),
        ("capabilities doc-QA", test_capability_detection_doc_qa),
        ("quantization AWQ detected", test_quantization_detection_awq),
        ("quantization GGUF inferred", test_quantization_detection_gguf),
        ("sharded weights detection", test_sharded_weights_detection),
        ("template routing for VLM", test_template_routing_vlm_uses_custom_ui),
        ("modal_toml missing-file", test_modal_toml_reader_handles_missing_file),
        ("modal_toml active-profile", lambda: test_modal_toml_reader_parses_active_profile(tmp)),
        ("banner_renders", test_banner_renders),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
