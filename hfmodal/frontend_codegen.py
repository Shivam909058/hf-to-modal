"""Step 4: Frontend codegen.

Picks a UI template based on the model's pipeline tag, then asks an LLM to
customize the placeholders for this specific model (defaults, sliders,
description). The customized HTML is wrapped in a tiny Modal asgi app so the
demo gets its own public URL.
"""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

import anyio
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions
from claude_agent_sdk.types import AssistantMessage

from .analyzer import ModelAnalysis


# Pipeline tag → template filename. Anything not in this map falls back to default.
TEMPLATE_MAP = {
    "text-generation": "text-generation.html",
    "text2text-generation": "text-generation.html",
    "conversational": "text-generation.html",
    "text-to-image": "text-to-image.html",
    "image-to-image": "image-to-image.html",
    "image-to-text": "default.html",
    "text-to-speech": "text-to-speech.html",
    "automatic-speech-recognition": "automatic-speech-recognition.html",
    "audio-to-audio": "audio-to-audio.html",
    "text-to-video": "text-to-video.html",
}


_FRONTEND_SYSTEM = """You are customizing a pre-built HTML/JS template for a specific
HuggingFace model. The template has `{{PLACEHOLDER}}` tokens you must replace.

You will get: the analysis JSON, the endpoint URL, and the raw template.
Output ONLY a single JSON object mapping each placeholder name (without braces) to its
replacement string. No fences, no prose, no commentary.

Required mappings (every key listed here must be set, even if you fall back to a default):

| Placeholder              | What it should be                                                |
|--------------------------|------------------------------------------------------------------|
| ENDPOINT_URL             | The exact endpoint URL provided. Verbatim, no edits.             |
| MODEL_NAME               | Short display name (e.g. "Stable Diffusion XL"). 2-4 words. No quotes. |
| MODEL_DESCRIPTION        | ONE short sentence from the README. Plain text, no markdown, ≤120 chars. |
| DEFAULT_PROMPT           | A sensible example PROMPT for THIS specific model.               |
| DEFAULT_TEXT             | A sensible example TEXT input (TTS template uses this).          |
| DEFAULT_BODY             | A JSON-encoded example request body (default template uses this).|
| DEFAULT_STEPS            | Inference steps appropriate for the model family.                |
| DEFAULT_GUIDANCE         | Guidance scale appropriate for the model family.                 |
| DEFAULT_MAX_TOKENS       | Max-tokens default appropriate for chat (≤512 is sane).          |
| DEFAULT_TEMPERATURE      | Sampling temperature default (0.7 is usually safe).              |

Per-family defaults — match these unless the model card overrides:

  | Family                      | DEFAULT_STEPS | DEFAULT_GUIDANCE |
  |-----------------------------|---------------|------------------|
  | SDXL / SD3 / Flux base      | 30            | 7.0              |
  | SDXL-Turbo / SD-Turbo / LCM | 1-4           | 0.0              |
  | SDXL-Lightning              | 4             | 0.0              |
  | Hyper-SD                    | 1-8           | 0.0              |
  | Cog / video diffusion       | 50            | 6.0              |

  | Family                      | DEFAULT_MAX_TOKENS | DEFAULT_TEMPERATURE |
  |-----------------------------|--------------------|---------------------|
  | Chat (Llama / Qwen / Phi)   | 256                | 0.7                 |
  | Code-focused (Codellama)    | 512                | 0.2                 |
  | Reasoning (o1-style)        | 1024               | 0.6                 |

Output the JSON object only — no fences, no prose."""


# Visual design system shared by both frontend prompts. Keeping this as a string
# constant so a single source of truth governs every generated UI.
_DESIGN_SYSTEM = """
Visual design system (use these exact CSS variables — they match the built-in templates):

  :root {{
    color-scheme: dark;
    --bg:     #0b0d10;
    --panel:  #14181d;
    --border: #262b33;
    --fg:     #e7ecf3;
    --muted:  #7c8694;
    --accent: #7c5cff;
    --good:   #3ddad7;   /* status: ready */
    --warm:   #ffb347;   /* status: warming up / loading */
    --bad:    #888;      /* status: unreachable */
  }}

  Typography: `font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;`
  Spacing:    16px gutters, 12-20px padding inside panels, 8-12px between fields.
  Radii:      6-10px (buttons 8px, panels 10px).
  Buttons:    accent background, white text, font-weight 600, no border.
  Inputs:     bg = var(--bg), border = 1px solid var(--border), radius 6px, padding 8-12px.
"""


_CUSTOM_UI_SYSTEM = f"""You are writing a complete, self-contained single-file HTML/JS UI
for a HuggingFace model deployed on Modal. There is NO pre-built template for this model's
modality, so you design the UI from scratch.

You will receive:
1. The analysis JSON, including a `capabilities` dict listing exactly what the model
   accepts and produces (text / image / audio / video / pdf, with primary modality).
2. The endpoint URL to POST to.
3. The generated `app.py` so you can read the actual request/response shapes.

# STEP 0 — Mandatory capability research (do this BEFORE designing anything)

You MUST resolve the model's true input/output surface before writing markup. Don't
assume "text-generation pipeline_tag" means text-only — many `text-generation`-tagged
models (Llava, Qwen2-VL, Pixtral, Gemma3, Phi-3.5-V, MiniCPM-V, InternVL, PaliGemma)
ALSO accept images. Some take audio (Qwen2-Audio, Phi-4-Multimodal). Some take PDFs.

Your sequence:

1. **Read `analysis.capabilities`.** It includes:
     - `accepts_text`, `accepts_image`, `accepts_audio`, `accepts_video`, `accepts_pdf`
     - `outputs_text`, `outputs_image`, `outputs_audio`, `outputs_video`
     - `is_multimodal_input` (True if more than one accepts_* is True)
     - `primary_input`, `primary_output`
     - `all_inputs`, `all_outputs` (ordered lists)
     - `evidence` (short hints explaining why each flag was set)

2. **Read the generated `app.py`.** This is the ground truth for which fields the
   FastAPI endpoint actually accepts. Look at the Pydantic model OR the raw JSON
   parsing. Match your form fields to those keys.

3. **Cross-check with the model card** if anything is ambiguous. WebFetch
   `https://huggingface.co/<model_id>` and look at the "Quickstart" / "Inference"
   code block. The arguments they pass to the model are the arguments your UI must
   collect.

4. **Build a UI that matches the union of all real inputs.** Examples:
     - VLM (text + image input): chat interface WITH an image upload button. Each
       message bubble can have an attached image preview.
     - Audio-LM (text + audio input): chat with mic-record/upload affordance per
       turn.
     - Document QA (image + pdf + text): file upload (accepting both image AND
       application/pdf) + question text input.
     - Image-to-text only: image upload, output text.
     - Video understanding: video upload, output text.

# What `analysis.capabilities` means in practice

| capabilities flags                                            | Build this UI                                     |
|---------------------------------------------------------------|---------------------------------------------------|
| accepts_text only, outputs_text                               | Plain chat (textarea + send + log)                |
| accepts_text + accepts_image, outputs_text                    | Chat with optional image-attach button per message |
| accepts_text + accepts_audio, outputs_text                    | Chat with mic-record button per message           |
| accepts_text + accepts_pdf (+image), outputs_text             | File upload (accept "image/*,application/pdf") + question |
| accepts_image only, outputs_text                              | Single-image upload + caption/answer pane          |
| accepts_audio only, outputs_text                              | Mic recorder/upload + transcript pane              |
| accepts_audio only, outputs_audio                             | Mic in → audio player out                          |
| accepts_text only, outputs_image                              | Prompt textarea + image gallery                    |
| accepts_text + accepts_image, outputs_image                   | Image upload + prompt textarea + image gallery     |
| accepts_video only, outputs_text                              | Video upload + answer pane                         |
| accepts_text only, outputs_video                              | Prompt textarea + video player                     |
| outputs_audio (any input) + analysis says streaming/full-duplex | Render the out_of_scope card; no input form       |

# Hard requirements

## File shape
- ONE self-contained `.html` file. Inline CSS, inline JS, ZERO external resources.
- Output starts with `<!doctype html>` and ends with `</html>`. No fences, no prose.

### BANNED — these have caused real failures

The deployed frontend runs on a Modal container that may not have outbound network
access to arbitrary CDNs. Any of these will produce a broken UI:

- `<script src="https://cdn.tailwindcss.com">` or any other CDN script tag
- `<link href="https://fonts.googleapis.com/...">` (use system fonts only — the design
  system above already uses `ui-sans-serif, system-ui` which works without any download)
- `<link rel="stylesheet" href="https://cdn.jsdelivr.net/...">` or any external CSS
- `<script src="https://unpkg.com/...">` — no React, Vue, htmx, alpine.js, etc.
- `@import url("https://...")` inside `<style>` — also banned
- `<img src="https://...">` for decorative images — use inline SVG or skip
- `fetch("https://...")` to anything that isn't the model's own ENDPOINT_URL — no
  Google Analytics, no telemetry, no third-party APIs. The ONLY allowed `fetch()`
  destinations are `ENDPOINT_URL` and `ENDPOINT_URL/health`.
- `import` statements in `<script>` modules pointing to CDN URLs

If you need a chart, draw it on a `<canvas>` with a few lines of JS. If you need an
icon, use a unicode glyph or a tiny inline SVG. The design system's CSS variables
already give you a complete look — DO NOT pull in Tailwind / Bootstrap / etc.

## Visual design (mandatory — match the built-in templates)
{_DESIGN_SYSTEM}

## Layout
- Header at top: `<h1>{{MODEL_NAME}}</h1>` + one-line description. To the right of the
  header, a status indicator (a small colored dot + label) wired to the backend's
  `/health` endpoint. See "Status indicator" below.
- Main panel: inputs matching the model's modality. Use `<details>` for advanced
  parameters so the default UI stays clean.
- Output panel: rendering of the response. Use `<pre>` for text, `<img>` for images,
  `<audio>` for audio, `<video>` for video, `<canvas>` for overlays (object detection
  bounding boxes, segmentation masks, depth maps).
- Submit button (or equivalent): disabled while a request is in flight, with a
  "warming up" message on first request (cold-start UX, see below).

## Modality-specific UI patterns (pick the one matching `analysis.pipeline_tag`)
- `feature-extraction` / `sentence-similarity`: two text inputs → cosine similarity
  bar + vector preview (first 8 dims).
- `zero-shot-classification`: text + comma-separated labels → horizontal bar chart of
  scores per label.
- `text-classification` / `sentiment`: text → score chips.
- `object-detection`: image upload → render image on `<canvas>` with bbox overlays
  (each box labeled with class + confidence).
- `image-segmentation`: image upload → mask overlay on canvas.
- `depth-estimation`: image upload → side-by-side source + depth visualization
  (greyscale or viridis).
- `token-classification` / NER: text input → entities highlighted inline as colored
  spans with class label tooltips.
- `image-to-text` / captioning: image upload → caption text below.
- `visual-question-answering`: image upload + question text → answer text.
- `tabular-classification`/`tabular-regression`: simple form with named fields
  (read field list from the analysis if available).

## Status indicator (mandatory)
Poll `GET <ENDPOINT_URL>/health` every 30s and on page load. Render a small dot:
- green (var(--good)) + "ready" if the response is 200 with `{{"ready": true}}` (or no
  `ready` field — assume ready if the JSON parses)
- orange (var(--warm)) + "warming up" if 200 but `ready: false` or an error_-like body
- gray (var(--bad)) + "unreachable" if fetch throws or non-2xx

If `out_of_scope: true` in the health body, show orange + "out of scope" and disable
the submit button — render the reason in the output panel on page load.

## Request handling (mandatory robustness)

Submit handler must:
1. Build the request body from the form. Match the keys the backend's app.py reads.
   When unsure, send BOTH common spellings (e.g. for chat: include both `prompt` and
   `messages`; for max-tokens: include both `max_tokens` and `max_new_tokens`).
2. POST to the endpoint URL. On 4xx (other than 401/403), retry once with a fallback
   body shape.
3. On success: render the result. Accept multiple common output keys
   (`text`, `output`, `response`, `image_b64`, `audio_b64`, `transcription`).
4. If the response body is `{{"error": "out_of_scope", ...}}`, render it as a clean
   info card (NOT raw JSON). Show the `reason`, link to `see` (URL), and stop.
5. If the response body is `{{"error": <other>}}`, show "Model error: <error>" cleanly.
6. On fetch exception: show "Error: <message>" + a hint that cold-start can take 30-120s.
7. Always re-enable the submit button in `finally`.

## Cold-start UX (mandatory)
Track a `warmedUp` flag (initially false). On first submit, the loading message says
"Warming up the GPU (first request only, can take up to 2 min)…" instead of just
"Loading…". Set `warmedUp = true` after the first successful response.

## Encoding patterns
- Image upload: `FileReader.readAsDataURL` → strip the `data:image/...;base64,` prefix
  → send raw base64 in `image_b64`.
- Audio recording: `MediaRecorder` (webm/ogg) → `arrayBuffer` → base64 → send in
  `audio_b64` with the recorded `mime`.
- Image response: prepend `data:image/png;base64,` if backend doesn't include it,
  set as `<img>` src.
- Audio response: same pattern with `data:audio/wav;base64,`.

# Reference snippet (you can copy this status-indicator block verbatim)

```html
<span id="status" style="margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);">
  <span id="dot" style="width:8px;height:8px;border-radius:50%;background:var(--bad)"></span>
  <span id="statusLabel">checking…</span>
</span>
<script>
  const ENDPOINT = "<INSERT_ENDPOINT_URL>";
  function pollHealth() {{
    fetch(ENDPOINT.replace(/\\/+$/, "") + "/health", {{ method: "GET" }})
      .then(r => r.ok ? r.json().catch(() => ({{}})) : null)
      .then(data => {{
        const dot = document.getElementById("dot");
        const lbl = document.getElementById("statusLabel");
        if (data && data.out_of_scope) {{ dot.style.background = "var(--warm)"; lbl.textContent = "out of scope"; }}
        else if (data) {{ dot.style.background = "var(--good)"; lbl.textContent = "ready"; }}
        else {{ dot.style.background = "var(--warm)"; lbl.textContent = "warming up"; }}
      }})
      .catch(() => {{
        document.getElementById("dot").style.background = "var(--bad)";
        document.getElementById("statusLabel").textContent = "unreachable";
      }});
  }}
  pollHealth(); setInterval(pollHealth, 30000);
</script>
```

Output ONLY the raw HTML — start with `<!doctype html>` and end with `</html>`."""


# Each template's input surface — used to decide whether it covers the model's
# real capabilities (vs. falling through to custom-UI generation).
TEMPLATE_INPUTS = {
    "text-generation.html":            {"text"},
    "text-to-image.html":              {"text"},
    "image-to-image.html":             {"text", "image"},
    "text-to-speech.html":             {"text"},
    "automatic-speech-recognition.html": {"audio"},
    "audio-to-audio.html":             {"audio"},  # text prompt is optional, revealed by /health
    "text-to-video.html":              {"text"},
    "default.html":                    set(),  # always falls through if anything specific is needed
}


def _template_matches_capabilities(pipeline_tag: str, caps: dict) -> bool:
    """Return True only if the template's input surface covers all the inputs
    the model actually accepts. If the model takes images but the template only
    takes text, return False so we route to custom-UI generation instead.
    """
    fname = TEMPLATE_MAP.get(pipeline_tag)
    if not fname or fname not in TEMPLATE_INPUTS:
        return False
    template_inputs = TEMPLATE_INPUTS[fname]
    actual_inputs = set(caps.get("all_inputs") or [])
    # `pdf` and `video` are never in templates — anything with those needs custom UI
    if {"pdf", "video"} & actual_inputs:
        return False
    return actual_inputs.issubset(template_inputs)


def _load_template(filename: str) -> str:
    return (resources.files("hfmodal.templates") / filename).read_text()


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{\{([A-Z_]+)\}\}", text))


def _strip_fences(s: str) -> str:
    """Strip markdown fences from JSON output. JSON is permissive enough that a
    prose prefix usually breaks `json.loads` cleanly, and the caller already
    has a regex-fallback to find the first {...} block."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def _strip_html(text: str) -> str:
    """Bulletproof extraction of a `<!doctype html>...</html>` document from
    possibly-noisy LLM output. Mirrors backend_codegen._strip_code_fences but
    for HTML — handles markdown fences, prose prefixes, and prose-on-same-line.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:html)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()

    # Find the first plausible HTML start token anywhere in the text.
    m = re.search(r"<!doctype\s+html|<html[\s>]", text, re.IGNORECASE)
    if m:
        text = text[m.start():]

    # Trim anything after </html>
    end = re.search(r"</html\s*>", text, re.IGNORECASE)
    if end:
        text = text[: end.end()]

    return text.strip()


async def _customize(template: str, analysis: ModelAnalysis, endpoint_url: str) -> dict[str, str]:
    placeholders = sorted(_placeholders(template))
    prompt = (
        f"Endpoint URL: {endpoint_url}\n\n"
        f"Analysis:\n```json\n{analysis.to_json()}\n```\n\n"
        f"Template placeholders to fill: {placeholders}\n\n"
        "Output the JSON mapping now."
    )
    options = ClaudeAgentOptions(model="claude-opus-4-7", system_prompt=_FRONTEND_SYSTEM)
    text = ""
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if hasattr(block, "text"):
                        text += block.text

    text = _strip_fences(text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}

    # always honor the endpoint URL we passed in, regardless of LLM
    data["ENDPOINT_URL"] = endpoint_url
    # supply safe fallbacks for any missing keys so render never fails
    fallbacks = {
        "MODEL_NAME": analysis.model_id,
        "MODEL_DESCRIPTION": analysis.llm_summary or analysis.pipeline_tag or "",
        "DEFAULT_PROMPT": "",
        "DEFAULT_TEXT": "Hello world.",
        "DEFAULT_BODY": '{"prompt": "Hello"}',
        "DEFAULT_STEPS": "30",
        "DEFAULT_GUIDANCE": "7.0",
        "DEFAULT_MAX_TOKENS": "256",
        "DEFAULT_TEMPERATURE": "0.7",
    }
    for k in placeholders:
        data.setdefault(k, fallbacks.get(k, ""))
    return {k: str(v) for k, v in data.items()}


def _render(template: str, values: dict[str, str]) -> str:
    out = template
    for k, v in values.items():
        out = out.replace("{{" + k + "}}", v)
    return out


def _build_frontend_app(html: str, analysis: ModelAnalysis) -> str:
    slug = re.sub(r"[^a-zA-Z0-9-]+", "-", analysis.model_id.lower()).strip("-")[:40] or "hf-model"
    # json.dumps gives us a safely-escaped Python string literal that survives
    # any contents — CSS braces, quotes, backslashes, the lot.
    html_literal = json.dumps(html)
    return f'''"""Auto-generated frontend server for {analysis.model_id}."""
import modal

app = modal.App("{slug}-ui")
image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")

HTML = {html_literal}

@app.function(image=image, scaledown_window=300)
@modal.asgi_app()
def web():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    api = FastAPI()

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML

    return api
'''


async def _author_custom_ui(
    analysis: ModelAnalysis,
    endpoint_url: str,
    backend_code: str,
) -> str:
    """Have the LLM write a self-contained HTML UI from scratch.

    Used when no template matches the pipeline tag, or when --custom-ui is set.
    The backend `app.py` is passed in so the UI's request/response shape matches
    what the model actually exposes.
    """
    prompt = (
        f"Endpoint URL: {endpoint_url}\n\n"
        f"Model analysis:\n```json\n{analysis.to_json()}\n```\n\n"
        f"Generated backend `app.py` (use this to infer the request/response shape):\n"
        f"```python\n{backend_code[:12000]}\n```\n\n"
        "Produce the complete HTML now."
    )
    options = ClaudeAgentOptions(model="claude-opus-4-7", system_prompt=_CUSTOM_UI_SYSTEM)
    text = ""
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if hasattr(block, "text"):
                        text += block.text
    return _strip_html(text)


async def generate_frontend(
    analysis: ModelAnalysis,
    endpoint_url: str,
    out_dir: Path,
    *,
    custom_ui: bool = False,
    backend_code: str | None = None,
) -> tuple[Path, Path]:
    """Generate the demo UI and a Modal app that serves it.

    Strategy:
    - If the model's pipeline tag has a hand-written template, use it (fast, reliable).
    - Otherwise (or when `custom_ui=True`), have the LLM write the whole HTML from scratch.

    Returns (frontend_html_path, frontend_app_py_path).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = analysis.pipeline_tag or ""
    has_template = pipeline in TEMPLATE_MAP

    # Templates assume single-modality inputs that match the pipeline_tag. A
    # text-generation tag plus accepts_image=True (a VLM like Llava / Qwen2-VL /
    # Pixtral / Gemma3) does NOT fit the chat template — there's no image-upload
    # field in it. Force the custom-UI path whenever the model's actual input
    # surface is wider than the template covers.
    caps = analysis.capabilities or {}
    extra_inputs = bool(caps.get("is_multimodal_input"))
    template_covers = _template_matches_capabilities(pipeline, caps)

    if has_template and not custom_ui and not extra_inputs and template_covers:
        template_name = TEMPLATE_MAP[pipeline]
        template = _load_template(template_name)
        values = await _customize(template, analysis, endpoint_url)
        html = _render(template, values)
    else:
        if backend_code is None:
            raise ValueError(
                "Custom UI generation needs the generated backend code to infer the "
                "request/response shape. Pass backend_code= to generate_frontend()."
            )
        html = await _author_custom_ui(analysis, endpoint_url, backend_code)

    html_path = out_dir / "frontend.html"
    html_path.write_text(html)

    app_path = out_dir / "frontend_app.py"
    app_path.write_text(_build_frontend_app(html, analysis))

    return html_path, app_path


def generate_frontend_sync(
    analysis: ModelAnalysis,
    endpoint_url: str,
    out_dir: Path,
    *,
    custom_ui: bool = False,
    backend_code: str | None = None,
) -> tuple[Path, Path]:
    async def _wrap() -> tuple[Path, Path]:
        return await generate_frontend(
            analysis, endpoint_url, out_dir,
            custom_ui=custom_ui, backend_code=backend_code,
        )
    return anyio.run(_wrap)
