# hf-to-modal

> Paste a HuggingFace link. Get a live, interactive demo on Modal. That's it.

```
$ hf-to-modal TinyLlama/TinyLlama-1.1B-Chat-v1.0

──── Step 1/5  Analyzing HuggingFace repo ────
✓ task: text-generation   gpu: T4   size: 2100 MB
──── Step 2/5  Generating Modal backend (app.py) ────
✓ wrote .deploy/TinyLlama-1.1B-Chat-v1.0/app.py
──── Step 3/5  Validating with `modal run` (smoke test) ────
✓ smoke test passed (SMOKE_OK)
──── Step 4/5  Deploying to Modal cloud ────
✓ backend live at https://you--tinyllama-1-1b-chat-v1-0-model-web.modal.run
──── Step 5/5  Generating frontend UI ────
✓ live demo: https://you--tinyllama-1-1b-chat-v1-0-ui-web.modal.run
```

You give two things: a HuggingFace link and a Modal API key. If you don't pass the
key, the CLI reads `~/.modal.toml` (written by `modal token new`) — and if that's
also absent, it prompts you. Everything else is figured out automatically.

## How it works

A 5-step pipeline:

1. **Repo Analyzer** — pulls metadata, README, and `config.json` from the HF Hub, then runs an LLM pass to flag LoRAs, `trust_remote_code`, gated weights, custom code, and to pick the right Modal GPU from the [canonical catalog](hfmodal/modal_gpus.py) (T4 / L4 / A10 / L40S / A100-40GB / A100-80GB / RTX-PRO-6000 / H100 / H200 / B200).
2. **Backend Codegen** — Claude writes a Modal `app.py`, with WebSearch access to Modal's docs so it stays current. The generated file includes a `@app.local_entrypoint()` smoke test. Output is `py_compile`-linted with one auto-retry on syntax failure.
3. **Validate with `modal run`** — actually runs the model on Modal once via the local_entrypoint to confirm it loads and responds (prints `SMOKE_OK`). On failure, the error is fed back to the codegen LLM and `app.py` is regenerated. Up to 2 attempts. Cheaper than discovering the model is broken after a deploy.
4. **Deploy to Modal** — `modal deploy app.py` publishes the public `.modal.run` endpoint URL.
5. **Frontend Codegen** — picks an HTML template by pipeline tag (chat / prompt-box / image upload / audio recorder / etc.), Claude customizes the per-model defaults, the customized HTML is wrapped in a tiny Modal asgi app and deployed to its own URL. **For modalities without a built-in template, the LLM authors a complete custom UI from scratch using the analysis + the generated `app.py` to infer request/response shape.** Force this path with `--custom-ui`.

## Install

Directly from GitHub:

```bash
pip install git+https://github.com/Shivam909058/hf-to-modal.git
```

Or clone for local development:

```bash
git clone https://github.com/Shivam909058/hf-to-modal.git
cd hf-to-modal
pip install -e .
```

You also need:
- **Claude Code** installed locally (the `claude-agent-sdk` shells out to it).
- A Modal account. Get tokens at https://modal.com/settings/tokens — or run `modal token new` once and the CLI will pick them up from `~/.modal.toml` automatically.

## Usage

```bash
# basic — uses ~/.modal.toml or prompts if missing
hf-to-modal TinyLlama/TinyLlama-1.1B-Chat-v1.0

# explicit creds
hf-to-modal --modal-token-id ak-… --modal-token-secret as-… meta-llama/Llama-3.1-8B-Instruct

# gated repo
hf-to-modal --hf-token hf_… meta-llama/Llama-3.1-70B-Instruct

# skip the UI, just deploy the backend
hf-to-modal --no-frontend openai/whisper-large-v3

# force the LLM to author the UI from scratch (bypass templates)
hf-to-modal --custom-ui prajjwal1/bert-tiny

# pick a different banner palette
hf-to-modal --palette aurora distilgpt2
```

Inputs accepted: full URLs (`https://huggingface.co/org/model`) or bare ids (`org/model`).

## Output layout

```
.deploy/<model-name>/
├── analysis.json        # the structured analysis from Step 1
├── app.py               # generated Modal backend
├── frontend.html        # rendered UI
└── frontend_app.py      # generated Modal asgi app that serves the UI
```

Both `app.py` and `frontend_app.py` are real, hand-editable Modal apps — if codegen got something wrong you can patch them and re-run `modal deploy` directly.

## Supported pipeline types (UI templates)

- `text-generation` / `conversational` → chat UI with streaming SSE support
- `text-to-image` → prompt + parameter sliders + image gallery
- `image-to-image` → upload + prompt + before/after view
- `text-to-speech` → text → audio player
- `automatic-speech-recognition` → mic recorder + file upload → transcript
- `text-to-video` → prompt → video player
- (anything else falls back to a raw JSON request/response panel)

Adding a new modality means dropping an HTML file in `hfmodal/templates/` and adding the tag to `TEMPLATE_MAP` in `frontend_codegen.py`.

## Cost / billing

Deployments run against **your** Modal account using your token. Modal bills you directly for GPU + image build time. Scaledown window defaults to 5 minutes so idle apps cost nothing.

## Status / roadmap

Three safety nets in place:

1. **py_compile lint + 1 retry** on the generated backend (catches syntax/import errors before we even shell out to Modal).
2. **`modal run` smoke test** before deploy — actually loads the model on a real GPU and runs inference once. On failure, the error is fed to the codegen LLM and `app.py` is regenerated. Up to 2 attempts.
3. **UI placeholder fallbacks** so render never breaks even if the LLM omits a key.

Open work:

- Streaming progress events from Modal's deploy output (currently captured as one block).
- Auto-retry on `modal deploy` failure (separate from validation — networking flakiness, region capacity, etc.).
- More templates (zero-shot classification, sentence-similarity, etc.) — though `--custom-ui` already covers anything the templates miss.
- Optional cost preview before deploy (estimate $/hr from chosen GPU + scaledown_window).
