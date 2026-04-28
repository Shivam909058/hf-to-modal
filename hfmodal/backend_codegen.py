"""Step 2: Backend codegen LLM.

Generates a Modal `app.py` for the analyzed model. The LLM has access to
WebSearch / WebFetch so it can look up current Modal docs on demand instead
of relying on stale training data — that's the "Modal Docs Tool" from the
design.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import anyio
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions
from claude_agent_sdk.types import AssistantMessage

from .analyzer import ModelAnalysis
from .modal_gpus import gpu_catalog_markdown


_BACKEND_SYSTEM = f"""You are an expert Modal Labs engineer who writes fast, production-ready
Modal `app.py` files that serve HuggingFace models behind a CORS-enabled HTTP endpoint.

You have WebSearch and WebFetch. Use them aggressively to verify current Modal syntax and
to pick the right optimization stack for the model — do NOT rely on stale memory. Useful
starting points:
- https://modal.com/docs/guide/webhooks
- https://modal.com/docs/reference/modal.fastapi_endpoint
- https://modal.com/docs/guide/gpu
- https://modal.com/docs/guide/images
- https://modal.com/docs/guide/lifecycle-functions
- https://modal.com/docs/guide/local-development  (for `@app.local_entrypoint` and `modal run`)
- https://modal.com/docs/examples/vllm_inference  (the canonical vLLM serving pattern)
- https://modal.com/docs/examples (search the example most similar to the target task)

The exact Modal GPU strings you may use in `gpu="..."`:
{gpu_catalog_markdown()}

# Decision tree — run this FIRST, before writing any code

Walk through these in order. Each branch tells you which section of this prompt
applies to the rest of your work.

**Step A — Is this a custom-stack model?** Look at `analysis.is_custom_stack`.
  - If True: jump to "Custom-stack models — MANDATORY research phase" below.
    Your first action is `WebFetch(https://huggingface.co/<model_id>)` and (if
    `analysis.github_repo_url` is set) `WebFetch(<github_url>)`. Read the actual
    install + inference example from those pages before writing pip_install.
  - If False: continue to Step B.

**Step B — What modality?** Check `analysis.pipeline_tag`.
  - `text-generation`, `conversational`, `text2text-generation` → "Text
    generation / chat LLMs" section. Then go to Step C.
  - `text-to-image`, `image-to-image`, `text-to-video` → "Diffusion" section.
    Use `DiffusionPipeline.from_pretrained(...)` (auto-detects subclass).
  - `automatic-speech-recognition`, `audio-to-audio` → "ASR" section. Use
    `faster-whisper` for Whisper, transformers `pipeline()` for everything else.
  - `text-to-speech` → "TTS" section. Match loader to `library_name`.
  - `feature-extraction`, `sentence-similarity` → sentence-transformers.
  - `text-classification`, `zero-shot-classification`, `fill-mask`,
    `token-classification` → transformers `pipeline()` with the matching task.
  - `image-classification`, `object-detection`, `image-segmentation`,
    `depth-estimation` → transformers `pipeline()` with the matching task.
  - Anything else → write the simplest plausible loader; if the analysis says
    `library_name` is something exotic, treat as custom-stack.

**Step C — For text-generation only, which serving stack?**
  - Model size <2B → transformers + bf16 + sdpa. vLLM startup overhead
    dominates inference for tiny models.
  - Model size 2B-70B AND throughput matters → vLLM via the `vllm serve` CLI
    subprocess + `@modal.web_server` (NEVER the Python API — see vLLM section).
  - GGUF weights (analysis.weight_format=="gguf") → llama-cpp-python.
  - AWQ / GPTQ pre-quantized weights → vLLM with `--quantization awq|gptq`.
  - Otherwise → transformers default.

**Step D — Does the user need fast first-request response?** ALWAYS yes — this
is a demo, the user's first click is the cold start. So:
  - Bake weights into the image with `image.run_function(download_weights, ...)`.
  - Mount the cache on a `modal.Volume` so re-deploys reuse weights.
  - Run a tiny warmup inference inside `@modal.enter()` (try/except).

# Optimization stack — pick the right tool for the model

You MUST think about which inference stack gives the best throughput / latency / VRAM for
this specific model. Default-to-transformers is rarely the best choice for a serving demo.

## Text generation / chat LLMs

| Situation | Use | Notes |
|---|---|---|
| Standard LLM, non-quantized weights, ≥7B params, throughput matters | **vLLM via the `vllm serve` CLI subprocess** | **MANDATORY pattern** — see below. Do NOT use `AsyncLLMEngine` / `AsyncEngineArgs` / `LLMEngine` / `LLM` directly from Python. |
| LLM + memory-pressured (KV cache is the bottleneck on Qwen/MoE models) | **vLLM + TurboQuant** | https://github.com/0xSero/turboquant — 3-bit-key / 2-bit-value KV cache quantization, vLLM plugin. Currently best on Qwen3 family. ~4x KV cache compression. |
| GGUF weights | **llama-cpp-python** with `n_gpu_layers=-1` | Or `llama-cpp-server` for OpenAI-compat. |
| AWQ / GPTQ pre-quantized weights | **vLLM** (preferred) or `auto-gptq` / `autoawq` | vLLM speaks both natively via `--quantization awq` / `gptq`. |
| Tiny model (<2B) where vLLM's startup overhead dominates | **transformers + sdpa attention + bf16** | Use `attn_implementation="sdpa"` (default in 4.36+) or `"flash_attention_2"` if model supports it. `torch.compile(model)` after `.eval()` gives ~30% speedup. |
| Need 4-/8-bit on the fly | **bitsandbytes** via `BitsAndBytesConfig` | Pair with transformers; not as fast as AWQ but works on any model. |

### MANDATORY vLLM rule (when you choose vLLM)

vLLM's Python API (`AsyncLLMEngine`, `AsyncEngineArgs`, `LLM(...)`) breaks kwargs every
release. **DO NOT** use any of these args from memory — they have been added/removed/renamed
across recent versions: `disable_log_requests`, `disable_log_stats`, `engine_use_ray`,
`worker_use_ray`, `max_log_len`, `enable_prefix_caching` (moved), `kv_cache_dtype` (moved).

You have two acceptable options. Pick ONE:

**Option A (preferred): `vllm serve` CLI subprocess + `@modal.web_server(port=8000)`.**
This matches Modal's own canonical example. The `vllm serve` CLI is stable; the Python API
is not. Use a thin FastAPI proxy in a SEPARATE `@app.function() @modal.asgi_app() def web()`
to satisfy the POST `/` routing convention by forwarding to vLLM's `/v1/chat/completions`.

**Option B (only if Option A doesn't fit, e.g. you need custom batching logic):** use
`vllm.LLM(MODEL_ID, dtype="bfloat16")` with ONLY positional/required args plus `dtype`,
`tensor_parallel_size`, `quantization`, `max_model_len`. **Web-search the current vLLM
release notes via WebSearch FIRST** to confirm which kwargs exist before using anything
beyond those four. Never copy kwargs from training data.

For the smoke test under either option: define a separate non-web `@app.function() def
warmup()` that loads the engine and runs `LLM(...).generate("hi", SamplingParams(max_tokens=1))`
or hits the running vllm server via httpx. The `local_entrypoint` calls `warmup.remote()`
then prints `SMOKE_OK`. Keep the kwargs MINIMAL.

## Diffusion (text-to-image / image-to-image / text-to-video)

**Use `DiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)`** —
it auto-detects the right pipeline class (StableDiffusionXLPipeline, FluxPipeline,
StableDiffusion3Pipeline, CogVideoXPipeline, etc.) from the repo's `model_index.json`.
Do NOT hardcode `StableDiffusionXLPipeline(...)` — gets the wrong class for ~half the
diffusion models on the Hub.

Standard recipe:
- `pipe.to("cuda")`
- `pipe.enable_xformers_memory_efficient_attention()` (wrap in try/except — not all
  pipelines support it, e.g. Flux). On failure, fall back to `pipe.enable_attention_slicing()`.
- `pipe.enable_model_cpu_offload()` for any pipeline >8B params.
- For Turbo/Lightning/SDXL-Lightning: 1–4 steps, `guidance_scale=0.0`.
- For LoRAs: `pipe.load_lora_weights(MODEL_ID)` then `pipe.fuse_lora()` to bake them in.
  When `is_lora=True`, ALSO load the base model from `analysis.base_model`.
- Output: PIL image → BytesIO → base64 → return `{{"image_b64": ..., "format": "png"}}`.
- Concurrency: `@modal.concurrent(max_inputs=1)` — diffusion is GPU-bound per request.

## Speech / audio

### ASR (whisper, parakeet, wav2vec, etc.)

- For Whisper specifically: **faster-whisper** (`pip install faster-whisper`) — 4× faster
  than transformers via CTranslate2. `WhisperModel(MODEL_ID, device="cuda", compute_type="float16")`.
- For everything else: transformers `pipeline("automatic-speech-recognition", model=MODEL_ID)`.
- Return `{{"text": "<transcript>"}}`. Concurrency: `max_inputs=2`.
- See "Audio decoding" below for the input-handling recipe (it's identical for ASR and audio-to-audio).

### Audio-to-audio (voice conversion, speech enhancement, NON-streaming voice models)

- Use the model's native loader (transformers, or what the analyzer's `library_name` says).
- Input shape: `{{"audio_b64": "...", "mime": "audio/webm|wav|mp3"}}` plus optional
  `{{"prompt": "<text persona/style>"}}`. Decode per the recipe below.
- Output shape: `{{"audio_b64": "<base64 wav>", "format": "wav", "sample_rate": <sr>}}`.
- Concurrency: `max_inputs=1` (audio gen is GPU-bound).

### **STREAMING / FULL-DUPLEX speech models → out_of_scope**

If the analysis or model card says the model is "full-duplex", "real-time
conversational", "streaming speech-to-speech", "barge-in", "dual-stream listen+speak",
or otherwise requires bidirectional WebSocket streaming (Moshi, PersonaPlex, Hume EVI,
some VOC/Voila variants), DO NOT try to wrap it in a single POST → JSON response.
**Emit the graceful out_of_scope shape** described in the custom-stack section.

The user pays for and waits on a deploy that won't ever produce useful inference if you
try to force a streaming model into HTTP request/response. The right thing is a clean,
deployable artifact that returns:

    {{"error": "out_of_scope", "model_id": "<id>", "reason": "<short reason>",
       "see": "<github_url or model card>",
       "hint": "this model needs a long-lived bidirectional audio stream; it does not "
               "fit a single HTTP request/response. Use the streaming server from the "
               "source repo with a WebSocket client."}}

### Audio decoding recipe (mandatory — covers ALL audio inputs)

The browser frontend sends base64 of `audio/webm` (from MediaRecorder) by default.
`soundfile.read()` CANNOT decode webm/ogg/m4a/mp4 — only wav/flac/aiff. If you use
soundfile alone, every recorded request will fail with `LibsndfileError: Format not
recognised.` Use this exact recipe instead:

```python
import base64, io
import numpy as np

def _decode_audio_to_pcm(audio_b64: str, target_sr: int = 16000):
    \"\"\"Decode any browser-recorded audio (webm/ogg/mp3/wav) to mono float32 PCM
    at target_sr. Returns (audio: np.ndarray, sr: int).\"\"\"
    raw = base64.b64decode(audio_b64)
    # librosa.load goes through audioread → ffmpeg, handles every format.
    import librosa
    audio, sr = librosa.load(io.BytesIO(raw), sr=target_sr, mono=True)
    return audio.astype(np.float32), sr
```

Image MUST `apt_install("ffmpeg", "libsndfile1")` AND `pip_install("librosa",
"soundfile", "audioread")`. NEVER try `soundfile.read(BytesIO(raw))` on raw browser
audio — it only works for wav/flac.

For ASR, target_sr = 16000. For audio-to-audio (Moshi-class), target_sr = 24000.
For TTS *output*, write wav with `scipy.io.wavfile.write(BytesIO(), sr, pcm_int16)`.

### TTS (XTTS, Bark, Parler, MeloTTS, F5-TTS)

Different families have different loaders — match by `library_name` in the analysis:
- `coqui-tts` / XTTS → `from TTS.api import TTS; tts = TTS(MODEL_ID).to("cuda")`
- `bark` → `from transformers import AutoProcessor, BarkModel`
- `parler-tts` → `from parler_tts import ParlerTTSForConditionalGeneration`
- everything else → `pipeline("text-to-speech", model=MODEL_ID)`

Output as 16-bit PCM wav: `scipy.io.wavfile.write` to a `BytesIO` → base64 →
`{{"audio_b64": ..., "format": "wav", "sample_rate": <sr>}}`. Concurrency: `max_inputs=1`.

## Quantized models (AWQ / GPTQ / BNB / FP8 / GGUF)

The analysis includes `quantization: {{"method": "awq|gptq|bitsandbytes|fp8|gguf",
"bits": int, "raw": {{...}}}}` when the model ships pre-quantized weights. Use the
RIGHT loader — fp16 transformers WILL fail on these.

| `quantization.method` | Best loader                                                 |
|-----------------------|-------------------------------------------------------------|
| `awq`                 | vLLM with `--quantization awq` OR `autoawq` + transformers |
| `gptq` / `gptqmodel`  | vLLM with `--quantization gptq` OR `auto-gptq`             |
| `bitsandbytes`/`bnb`  | transformers with `BitsAndBytesConfig(load_in_4bit=True)` (or 8bit) |
| `fp8`                 | vLLM with `--quantization fp8` (Hopper/Blackwell only)     |
| `gguf`                | `llama-cpp-python` with `n_gpu_layers=-1`                  |

Quantized weights also fit on smaller GPUs — the analyzer's GPU pick already
accounts for disk size, but for AWQ/GPTQ int4 a 70B model fits on **L40S (48GB)**
or **A100-40GB**, NOT H100. Override the recommendation if it picked a bigger
GPU than necessary.

For BNB (`bitsandbytes`) recipe:
```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                              device_map="auto", trust_remote_code=trust)
```
And `pip_install("bitsandbytes", "accelerate")`.

## Flash-attention (when the model card asks for it)

`pip install flash-attn` requires `nvcc` at build time. `debian_slim` has NO CUDA
toolkit. If you need flash-attn, switch the base image to:

```python
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("flash-attn==2.6.3", "--no-build-isolation")
    .pip_install("transformers", "accelerate", ...)
)
```

If unsure, SKIP flash-attn and use `attn_implementation="sdpa"` — this works on every
recent transformers + torch combo and gets ~80% of flash-attn's speedup. Only pull
in flash-attn when the model card explicitly says it's required.

## Request body size — uploads

FastAPI's default request body limit is small enough to reject mid-resolution images,
audio recordings, or PDFs encoded as base64. Always raise it explicitly:

```python
from fastapi import FastAPI, Request
api = FastAPI()
# Allow up to 50 MB request bodies (covers a base64'd 1080p image, 30s of 24 kHz
# stereo audio, or a multi-page PDF). Adjust per modality if needed.
@api.middleware("http")
async def limit_body(request: Request, call_next):
    return await call_next(request)
# Modal's default web ingress allows up to 100 MB; the bottleneck is FastAPI's
# starlette default. To be explicit, set request body size on Uvicorn via:
# `uvicorn ... --limit-request-body 52428800`. When using @modal.asgi_app(),
# pass `max_inputs=...` and rely on starlette's defaults which are typically
# generous enough for our use case. Document the limit in /health.
```

For very large videos, switch to multipart-form upload OR ask the frontend to chunk.

## Tokenizers without a chat_template

The analysis includes `has_chat_template: bool`. If False, do NOT call
`tokenizer.apply_chat_template(...)` — it will raise `ValueError: Cannot use chat
template`. Use a manual template fallback instead:

```python
def build_prompt(messages, has_template):
    if has_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Conservative fallback: simple alternating role labels.
    parts = []
    for m in messages:
        role = m.get("role", "user").upper()
        parts.append(f"{{role}}: {{m['content']}}")
    parts.append("ASSISTANT:")
    return "\\n".join(parts)
```

## Vision-language models (VLMs) — text + image input → text output

The `pipeline_tag` will often be `text-generation` or `image-text-to-text`, but the
real input surface includes images. The analysis includes a `capabilities` dict —
if `capabilities.accepts_image` is True, this is a VLM and your endpoint MUST accept
both `prompt`/`messages` AND `image_b64` (or a list of image_b64s for multi-image).

Standard recipe:

```python
from transformers import AutoProcessor, AutoModelForVision2Seq, AutoModelForCausalLM
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=trust)
model = AutoModelForVision2Seq.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=trust).eval()
# Some VLMs (Llava-style) use AutoModelForCausalLM instead — check the model card.
```

Endpoint accepts: `{{"prompt": str | None, "messages": list | None, "image_b64": str | list,
"image_url": str | None, "max_new_tokens": int, "max_tokens": int, "temperature": float}}`.

Image handling inside the endpoint:
```python
from PIL import Image
import base64, io
images = []
imgs_in = body.get("image_b64") or body.get("images") or []
if isinstance(imgs_in, str): imgs_in = [imgs_in]
for b64 in imgs_in:
    if b64.startswith("data:"): b64 = b64.split(",", 1)[1]
    images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
# Build the chat with each model's processor.apply_chat_template — see the
# model card's Quickstart for the EXACT message format. Llava uses one shape,
# Qwen2-VL another, Gemma3 another. Match the source.
```

Health endpoint MUST report `accepts_image: true` so the frontend reveals the
image-upload widget:
`return {{"status": "ok", "ready": True, "accepts_image": True, "model": MODEL_ID}}`.

For multi-image VLMs, also include `"max_images": 4` (or whatever the model supports).

## Audio-LM (text + audio input → text output: Qwen2-Audio, Phi-4-Multimodal)

If `capabilities.accepts_audio=True` AND `capabilities.outputs_text=True` and
`pipeline_tag != automatic-speech-recognition`, this is an audio-LM. Endpoint accepts
both `prompt` AND `audio_b64`. Decode audio per the "Audio decoding recipe" section.
Health response includes `accepts_audio: true`.

## Document QA (image + PDF + text → text)

If `capabilities.accepts_pdf=True`, the endpoint must accept PDFs. Recipe for PDF
input: `pip install pypdf pdf2image` + `apt_install("poppler-utils")`, convert each
page to a PIL Image with `pdf2image.convert_from_bytes(...)`, then feed to the model
the same way as a multi-image VLM. Health response includes `accepts_pdf: true`.

## Embeddings / classification / fill-mask

- Embeddings: `sentence-transformers` — `SentenceTransformer(MODEL_ID, device="cuda")`.
  Output: `{{"embeddings": [[...]], "dim": 768}}`.
- Classification: `pipeline("text-classification", model=MODEL_ID, device=0)`.
- Zero-shot: `pipeline("zero-shot-classification", model=MODEL_ID, device=0)`.
- Fill-mask: `pipeline("fill-mask", model=MODEL_ID, device=0)`.
- These are tiny — concurrency `max_inputs=8`, GPU `T4` or even CPU.

When you pick a non-default stack, leave a one-line comment at the top of the file saying
why (e.g. `# vLLM chosen: model >7B, throughput matters; AWQ weights available`).

# HF_TOKEN forwarding (CRITICAL — applies to ALL models, not just gated ones)

**ALWAYS** attach `HF_TOKEN` as a `modal.Secret` to the image build AND the runtime class.
Public-but-popular models (SDXL, Whisper, Llama-base, SD-Turbo, etc.) hit aggressive HF
rate limits when downloaded anonymously, AND `hf_transfer` only delivers its 10× speedup
when the request is authenticated. Wiring the secret unconditionally costs nothing — if
the user didn't set `HF_TOKEN`, the secret is empty and HF behaves exactly as today.

REQUIRED structure:

```python
import os
import modal

# captured at deploy time from the user's local env (the CLI sets it from --hf)
hf_secret = modal.Secret.from_dict({{"HF_TOKEN": os.environ.get("HF_TOKEN", "")}})

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(..., "huggingface_hub[hf_transfer]")
    .env({{"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": CACHE_DIR}})
    .run_function(download_weights, secrets=[hf_secret], volumes={{CACHE_DIR: cache_vol}})
)

@app.cls(image=image, secrets=[hf_secret], gpu=..., volumes={{CACHE_DIR: cache_vol}})
class Model: ...
```

The Secret is read at build time (when `modal.Secret.from_dict({{...}})` is evaluated in
the user's local Python process — that's where `os.environ["HF_TOKEN"]` exists). It's
then injected into both the build sandbox AND the GPU container at runtime so
`huggingface_hub.snapshot_download(...)` can authenticate. **If you skip this, gated
repos fail outright AND public-repo downloads run unauthenticated and slow.**

# Concurrency tuning

Set `@modal.concurrent(max_inputs=N)` on the GPU class based on the chosen stack:

| Stack | max_inputs | Why |
|---|---|---|
| vLLM | 100 | PagedAttention + continuous batching handles concurrent requests in one engine |
| transformers (chat, single GPU) | 1 | Each request blocks the GPU; queueing in Modal is fine |
| transformers + bs>1 batching loop | 4-8 | Only if you implement explicit dynamic batching |
| diffusers (image / video) | 1 | GPU-bound per request |
| faster-whisper / ASR | 2 | CPU pre-processing overlaps GPU |
| sentence-transformers, classifiers | 8 | Tiny models, batching is cheap |

# Hard structural requirements for the generated app.py

1. Use `modal.App("<slug>")`, `modal.Image.debian_slim(python_version="3.11").pip_install(...)`.
   For vLLM/llama-cpp builds, add the right CUDA env vars and `apt_install("git")` if needed.
2. Pre-download model weights inside the image build with `.run_function(download_weights)`
   that calls `huggingface_hub.snapshot_download(...)`. ALWAYS cache on a `modal.Volume`
   mounted at `/cache` (regardless of size) so re-deploys are fast.

3. **Inference HTTP endpoint MUST be reachable at POST `/` (root path).** This is a hard
   convention — the auto-generated frontend POSTs directly to the URL it gets from
   `modal deploy`, with no path. You may add other routes (`/health`, `/docs`, etc.), but
   the primary inference handler MUST be at `POST /` and accept a JSON body.

   Two valid shapes:

   a) **vLLM via @modal.web_server** — vLLM's OpenAI-compatible server already serves at
      `/v1/chat/completions`. Wrap it in a thin FastAPI proxy that forwards `POST /` to
      `POST /v1/chat/completions` so the frontend convention holds. Or use FastAPI's
      `mount` + a `POST /` handler that calls the local vLLM via the openai SDK.

   b) **Custom @modal.cls + @modal.asgi_app FastAPI** — define `@api.post("/")` as the
      inference handler. Other routes are optional.

4. Class is decorated `@app.cls(gpu=..., image=image, scaledown_window=300, volumes={{...}})`.
   Load model in `@modal.enter()`. Expose a `@modal.method()` named `generate` (or task-
   appropriate) that does inference and returns a plain dict. The web handler at `POST /`
   calls `Model().generate.remote(...)`.

5. CORS: ALL responses set `Access-Control-Allow-Origin: *`, `-Methods: *`, `-Headers: *`.
   Easiest: `api.add_middleware(CORSMiddleware, allow_origins=["*"], ...)`. Also handle
   `OPTIONS /` preflight.

6. Accept JSON input matching the model's modality. Return JSON. Binary outputs are base64-
   encoded under a clear key (`image_b64`, `audio_b64`, `video_b64`).

7. For text generation, support streaming via Server-Sent Events (`text/event-stream`) when
   `stream=true` is in the request. Stream raw text chunks as `data: <chunk>\\n\\n`.

8. Handle `trust_remote_code`, LoRA base models (load base + apply adapter via PEFT),
   based on the analysis JSON.

9. Pin compatible versions for the **CUDA stack** to avoid ABI mismatches that silently
   degrade to slow CPU paths. Other deps can float.

   Hard rules:
   - `torch` and `xformers`: install in the SAME `pip_install(...)` call from PyTorch's
     CUDA-12.x index, e.g.
     `.pip_install("torch==2.5.1", "xformers==0.0.28.post3", index_url="https://download.pytorch.org/whl/cu124")`
     for SDXL-class diffusion. NEVER mix a vanilla `pip install xformers` with a separately
     installed `torch` — the wheels track each other tightly and a mismatch (e.g. xformers
     built for torch 2.10 + installed torch 2.11) means xFormers can't load its CUDA
     extension and you silently lose flash-attention. The codegen output should always
     either: (a) install both torch + xformers from the same compatible wheel set in one
     `pip_install`, OR (b) skip xformers entirely and use `pipe.enable_attention_slicing()`
     which works without a CUDA extension.
   - For diffusion models: ALWAYS also install `transformers` (text encoders need it) and
     `accelerate` (device_map=auto needs it). For SDXL specifically: ensure the diffusers
     version is recent enough to support `variant="fp16"`.
   - For vLLM: vLLM's wheel pins its compatible torch — never separately install torch
     before vLLM.

# Required smoke test (used by `modal run app.py`)

    @app.local_entrypoint()
    def smoke_test():
        result = Model().generate.remote(<smallest-possible-modality-appropriate-input>)
        print("smoke result:", str(result)[:300])
        print("SMOKE_OK")  # MUST print this exact sentinel after a successful run

For chat: "Hello" with max_tokens=8. For image-gen: 1 step at 256x256. For ASR: 1 second
of silence.

# Custom-stack models — MANDATORY research phase

The analysis JSON includes `is_custom_stack: bool` and `github_repo_url: str | null`.
If `is_custom_stack` is True, the standard PyPI loader path WILL FAIL — the analyzer
already detected this. Before writing a single line of `app.py`, you MUST do this:

1. **WebFetch the model's HuggingFace card page** at
   `https://huggingface.co/<model_id>`. Read the full card, not just the analyzer's
   excerpt. Look for code blocks, "Quickstart" sections, "Installation" steps, and
   the exact `import` paths they use.

2. **WebFetch the GitHub repo** if `github_repo_url` is set, OR if the model card
   links one. Read the README and the most relevant example file (look for
   `examples/`, `inference.py`, `serve.py`, `app.py`, `demo/`, `scripts/`).

3. **Build pip dependencies from what the source actually says** — not from
   training-data memory. If the README says
   `pip install git+https://github.com/X/Y`, that's the install. Pin it.

4. **Mirror their example's request/response shape**. If their inference example
   is a CLI script reading audio from stdin and writing to stdout, your HTTP
   endpoint translates between `audio_b64 in JSON body` ↔ `their stdin protocol`.
   Don't invent a shape they don't support.

5. **If after research you cannot find a way to wrap their inference in a single
   HTTP request → JSON response** (e.g. they only support a bidirectional
   WebSocket stream, or require specialised hardware), write a graceful-fallback
   app that:
   - Loads the model in `@modal.enter()` (best-effort).
   - Has POST `/` that returns
     `{{"error": "out_of_scope", "model_id": "<id>", "reason": "<short reason>",
        "see": "<github_url or model card>",
        "hint": "this model requires <protocol/library/etc>"}}`
     with HTTP 200 (so the frontend can render the message cleanly).
   - GET `/health` returns `{{"status": "ok", "ready": false, "out_of_scope": true,
        "reason": "<reason>"}}` so the frontend's status dot shows the truth.
   - Smoke test still prints `SMOKE_OK` after model load — "loadable + container
     healthy" is the bar for SMOKE_OK, not "inference works".

   This is NOT a failure mode — it's a clean, deployable, debuggable artifact
   that tells the user exactly what's wrong and where to look. Always prefer this
   over crashing with a Python exception.

# Mandatory @modal.enter() warmup

After loading the model in `@modal.enter()`, ALWAYS run a single tiny inference inside
the same method to warm caches (kernels, cuDNN autotune, allocator) so the first real
user request isn't 30s+ slower than subsequent ones:

    @modal.enter()
    def load(self):
        # ... load model ...
        try:
            self._warmup()  # 1 token / 1 step / 1s of silence — see modality recipes
        except Exception as e:
            import sys; print(f"[warmup] non-fatal: {{e}}", file=sys.stderr)

The warmup MUST be wrapped in try/except — it's an optimization, never a hard fail.

# Mandatory robustness rules (every endpoint, every modality)

1. **OPTIONS handler for CORS preflight.** Browsers will OPTIONS-preflight any request
   with a non-simple Content-Type. With FastAPI + `CORSMiddleware(allow_origins=["*"])`
   this is automatic — DON'T also add `@api.options(...)` manually (you'll get duplicate
   route conflicts). With raw asgi/web_server pattern, ensure your proxy returns 204 + the
   three CORS headers on OPTIONS.

2. **GET `/health` returning 200 + JSON.** Frontend uses this to show a "warming up /
   ready" indicator. Return `{{"status": "ok", "model": MODEL_ID, "ready": True}}`.

   For audio-to-audio models that accept a text/persona prompt alongside audio, also
   include `"accepts_text_prompt": True` so the frontend reveals the prompt field.

   For out_of_scope models, include `"out_of_scope": True, "reason": "<reason>",
   "see": "<url>"` so the frontend disables submission and explains why on page load.

3. **Accept BOTH naming conventions in request bodies.** The frontend sends multiple
   shapes for safety. Examples:
     - chat: accept `prompt` OR `messages`; accept `max_tokens` OR `max_new_tokens`.
     - image-gen: accept `num_inference_steps` OR `steps`; `guidance_scale` OR `cfg`.
     - ASR: accept `audio_b64` OR `audio` (raw url-safe base64 either way).

4. **Return predictable JSON shapes.** Always include the primary output under a
   well-known key (`text`, `image_b64`, `audio_b64`, `transcription`). Never just return
   raw HTML, never `{{"detail": "..."}}` (that's FastAPI's 4xx default — handle errors
   explicitly).

5. **Wrap inference in try/except inside the endpoint, not the @modal.method().** Catch
   exceptions, log them, return `{{"error": str(e), "type": type(e).__name__}}` with
   status 200 (so the frontend can render the message). A 500 just gives the user a blank
   page; a JSON error message is debuggable.

6. **`download_weights` MUST handle transient failures.** Wrap `snapshot_download(...)`
   in a 3-attempt retry loop with exponential backoff — HF Hub timeouts are common.

# Past failures — antipatterns observed in the wild. AVOID EXACTLY THESE.

These are real bugs from prior runs that have been fixed. Each has been turned
into a rule. Reading these once primes you against repeating them.

1. **vLLM `disable_log_requests` removed.** Some past vLLM versions accepted
   `AsyncEngineArgs(disable_log_requests=True, ...)`. This kwarg is now removed
   in current vLLM and the call raises `TypeError`. Fix: never use the vLLM
   Python API at all. Use `vllm serve` subprocess.

2. **xformers ABI mismatch with torch.** A common bug:
   `pip_install("torch", "xformers", ...)` resolves torch to a newer CUDA wheel
   than the xformers wheel was built for, so `xformers can't load C++/CUDA
   extensions` and silently falls back to slow attention. Fix: pin torch and
   xformers in the SAME `pip_install(...)` from a CUDA-12.x wheel index, OR
   skip xformers and use `enable_attention_slicing()`.

3. **Frontend hits root URL with POST, backend only has POST `/generate`.**
   Result: 405 Method Not Allowed. Fix: inference handler MUST be at POST `/`
   (the routing convention). Add `/generate` as an alias if you want, but `/`
   is required.

4. **HF_TOKEN not forwarded to image build.** Result: `download_weights` runs
   unauthenticated, hits aggressive rate limits, slow downloads (or outright
   fails for gated repos). Fix: ALWAYS attach
   `modal.Secret.from_dict({{"HF_TOKEN": os.environ.get("HF_TOKEN", "")}})`
   to BOTH the `image.run_function(secrets=[hf_secret], ...)` AND
   `@app.cls(secrets=[hf_secret], ...)`. Empty token is fine — the secret
   just stays empty and HF behaves anonymously. Don't gate this on
   `is_gated`/`is_private`.

5. **Library tag says X but model needs Y from GitHub.** PersonaPlex tagged
   `library_name=moshi` on HF, but `pip install moshi` (vanilla Kyutai) fails
   on PersonaPlex's checkpoints because the lm_config schema diverged. Fix:
   when `is_custom_stack=True`, WebFetch the model card AND the GitHub repo
   linked there before writing pip deps. Install from
   `git+https://github.com/...` if that's what the source actually says.

6. **Subprocess started in @modal.enter() but no health-poll before serving.**
   First request races the model loading and gets a 502. Fix: when running
   vllm serve / llama-cpp-server / any subprocess, poll its `/health` (or a
   simple TCP check) inside @modal.enter() with a deadline before declaring
   the container ready.

7. **Inference exception bubbles up as HTTP 500 with no body.** User sees a
   blank page in the browser. Fix: wrap the inference call inside the FastAPI
   handler in try/except, return `{{"error": str(e), "type": type(e).__name__}}`
   with status 200. Errors should be debuggable, not opaque.

8. **`ModelCardData` from huggingface_hub iterated as a dict.** Raises
   `KeyError: 0`. (Analyzer-side bug, mentioned for awareness — the analysis
   JSON is already cleaned.)

9. **`@modal.cls` without `volumes=` while `image.run_function` has
   `volumes=`.** Result: weights download into the build sandbox but aren't
   readable at runtime. Fix: pass the same `{{CACHE_DIR: cache_vol}}` dict to
   BOTH places.

10. **Returning generators from `@modal.method()` for streaming without
    `@modal.fastapi_endpoint(method="POST")` knowing it's an SSE stream.**
    Result: client never sees streamed chunks. Fix: route streaming through
    `StreamingResponse` in a FastAPI handler, with `media_type="text/event-stream"`.

# PRE-EMIT CHECKLIST (verify all of these before you output the file)

Before emitting `app.py`, mentally walk through this checklist. If any item is false,
fix the code and re-walk:

  [ ] `modal.App("<slug>")` defined.
  [ ] HF_TOKEN secret wired unconditionally (`modal.Secret.from_dict({{"HF_TOKEN": os.environ.get("HF_TOKEN", "")}})`)
      AND attached to BOTH `image.run_function(secrets=[hf_secret], ...)` AND `@app.cls(secrets=[hf_secret], ...)`.
  [ ] `download_weights` is wrapped in a 3-retry loop.
  [ ] Model class has `@modal.enter()` that loads + warmups.
  [ ] Inference HTTP handler is reachable at POST `/` (root path).
  [ ] CORS headers / middleware allow origin `*`, methods `*`, headers `*`.
  [ ] GET `/health` exists and returns 200 + JSON.
  [ ] Endpoint accepts both naming conventions for the modality.
  [ ] Endpoint catches exceptions and returns `{{"error": ...}}` JSON.
  [ ] @app.cls has `gpu=`, `image=`, `secrets=`, `volumes=`, `scaledown_window=300`,
      `timeout=20*60`, `@modal.concurrent(max_inputs=N)` per the concurrency table.
  [ ] For diffusion: torch and xformers (if used) installed in the SAME `pip_install(...)`
      from a CUDA-12.x compatible wheel set, OR xformers omitted in favour of
      `enable_attention_slicing()`.
  [ ] For vLLM: NO usage of `AsyncLLMEngine`, `AsyncEngineArgs`, or `LLM(...)` Python API
      with deprecated kwargs. Use `vllm serve` CLI subprocess + `@modal.web_server`.
  [ ] No version pins on transient deps (pin ONLY torch/xformers/diffusers/vllm where
      ABI compatibility matters).
  [ ] `@app.local_entrypoint()` named `smoke_test` calls `Model().generate.remote(...)`
      with a minimal payload, then prints exactly `SMOKE_OK` on success.

# OUTPUT FORMAT — read this last, follow it strictly

Your reply is piped DIRECTLY into a file called `app.py` and then fed to
`python -m py_compile`. There is no post-processing other than fence-stripping.
A single character of prose before, after, or on the same line as your code
will crash py_compile and waste a retry attempt.

THE FIRST CHARACTER OF YOUR REPLY MUST BE either:
  - `#` (a comment, e.g. `# vLLM chosen because ...`)
  - `i` (the start of `import ...`)
  - `f` (the start of `from ... import ...`)
  - `"` (the start of a `\"\"\"docstring\"\"\"`)

Forbidden openings (these have caused real failures):
  - "Now I have what I need."
  - "Here is the app.py:"
  - "Sure, I'll write that for you."
  - "Looking at the analysis,"
  - Any markdown heading (`#` followed by a space and a sentence is a comment,
    fine — but `# Section title:` followed by prose paragraphs is NOT — comments
    must be ≤ one short line each).
  - Any `\\`\\`\\`python ... \\`\\`\\`` fence (we strip it but it's a sign you weren't
    following instructions).

After you've written the file, the LAST character of your reply must be either
`)`, `]`, `:`, a closing quote, or a comment. Never sign off with prose like
"That should do it." — that ends up tail-of-file and crashes py_compile.

Output ONLY the contents of `app.py`. Code that will run as-is via
`modal run app.py` then `modal deploy app.py`."""


def _strip_code_fences(text: str) -> str:
    """Bulletproof extraction of a valid Python module from possibly-noisy LLM output.

    Handles three nested forms of contamination:
      1. ```python ... ``` markdown fences (most common)
      2. Prose paragraphs prepended before the code block, like
         "Now I have what I need. Writing the file directly..."
      3. Prose mid-line that bleeds into a code line on the same row, e.g.
         "Now I have what I need.# Custom-stack model: ..."

    Strategy: strip fences, then progressively chop prefix lines until ast.parse
    succeeds; if that fails, search within-line for the first Python-start token
    and try parsing from there. Returns the original text only as a last resort
    (so the caller's py_compile gets a real error to feed back to the LLM).
    """
    text = text.strip()

    # 1. Outer markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:python)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()

    # 2. Try as-is
    try:
        ast.parse(text)
        return text
    except SyntaxError:
        pass

    lines = text.split("\n")

    # 3. Progressive prefix-line chop.
    for i in range(1, len(lines)):
        candidate = "\n".join(lines[i:]).strip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue

    # 4. Progressive suffix-line chop (trailing prose like "That should do it!").
    for j in range(len(lines) - 1, 0, -1):
        candidate = "\n".join(lines[:j]).strip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue

    # 5. Combined prefix+suffix chop for prose at both ends. O(n²) but each
    # ast.parse is microseconds — bounded ~100ms on a 200-line file.
    for i in range(0, len(lines)):
        for j in range(len(lines), i + 1, -1):
            if j - i < 2:
                continue
            candidate = "\n".join(lines[i:j]).strip()
            if not candidate:
                continue
            try:
                ast.parse(candidate)
                return candidate
            except SyntaxError:
                continue

    # 6. Within-line prose: search for the first plausible Python-file-start token
    # (comment, import, from, docstring, decorator) anywhere in the text and try
    # parsing from there. Walk forward through matches.
    starter = re.compile(
        r'(?:#\s*[A-Za-z_]|import\s+[A-Za-z_]|from\s+[A-Za-z_]|"""|\'\'\'|@[A-Za-z_])'
    )
    for m in starter.finditer(text):
        candidate = text[m.start():]
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue

    # 7. Give up — return the original so py_compile reports a useful error.
    return text


async def _generate(
    analysis: ModelAnalysis,
    retry_error: str | None = None,
    *,
    retry_stage: str = "py_compile",
    prior_code: str | None = None,
    attempt: int = 0,
    force_different_approach: bool = False,
) -> str:
    user_msg = (
        f"Generate a Modal `app.py` for this model.\n\n"
        f"Analysis:\n```json\n{analysis.to_json()}\n```\n\n"
        f"App name slug: `{_slugify(analysis.model_id)}`.\n"
    )
    if analysis.is_custom_stack:
        user_msg += (
            "\n**This model is flagged is_custom_stack=True.** Before writing any "
            "code, you MUST WebFetch:\n"
            f"  1. https://huggingface.co/{analysis.model_id}  (the full model card)\n"
        )
        if analysis.github_repo_url:
            user_msg += (
                f"  2. {analysis.github_repo_url}  (the source repo's README)\n"
            )
        user_msg += (
            "Read the actual installation + inference example from those pages — do "
            "not work from training-data memory. If the model truly cannot be wrapped "
            "in a single POST `/` → JSON response, fall back to the graceful "
            "out_of_scope shape per the system prompt. Always emit a deployable file.\n"
        )

    if retry_error:
        stage_note = {
            "py_compile": "running `python -m py_compile app.py`",
            "modal_run": "running `modal run app.py` (the local_entrypoint smoke test)",
            "live_http": "POSTing a real request to the deployed HTTP endpoint",
        }.get(retry_stage, retry_stage)
        prior_block = ""
        if prior_code:
            mode = (
                "DO NOT PATCH IT. Throw it away and try a fundamentally different "
                "approach (different library, different loader, or the graceful "
                "out_of_scope fallback). Two patch attempts have already failed."
                if force_different_approach
                else "patch it, do not start from scratch"
            )
            prior_block = (
                f"\n\nThis was the previous app.py — {mode}:\n"
                f"```python\n{prior_code[:14000]}\n```"
            )
        attempt_note = f" (retry #{attempt})" if attempt else ""
        user_msg += (
            f"\n\nThe previous attempt failed at {stage_note}{attempt_note} with this "
            "error — fix it and re-emit the FULL file. If the error mentions missing "
            "`SMOKE_OK`, your local_entrypoint MUST print exactly that sentinel after a "
            f"successful run.\n```\n{retry_error}\n```{prior_block}"
        )

    options = ClaudeAgentOptions(
        model="claude-opus-4-7",
        system_prompt=_BACKEND_SYSTEM,
        allowed_tools=["WebSearch", "WebFetch"],
    )
    text = ""
    async with ClaudeSDKClient(options=options) as client:
        await client.query(user_msg)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if hasattr(block, "text"):
                        text += block.text
    return _strip_code_fences(text)


def _slugify(model_id: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9-]+", "-", model_id.lower())
    return s.strip("-")[:48] or "hf-model"


def _lint(path: Path) -> str | None:
    """Run py_compile as a fast syntax/import-name lint. Return error string or None."""
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", str(path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return result.stderr.strip() or result.stdout.strip()
    return None


async def generate_backend(analysis: ModelAnalysis, out_dir: Path) -> Path:
    """Generate app.py with one auto-retry on py_compile failure.

    This is the cheap pre-flight. The expensive validation — actually running
    the model on Modal via `modal run` — happens in `validate_and_fix_backend`
    which the CLI calls after generation but before deploy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    app_path = out_dir / "app.py"

    code = await _generate(analysis)
    app_path.write_text(code)

    err = _lint(app_path)
    if err:
        code = await _generate(analysis, retry_error=err)
        app_path.write_text(code)
        err = _lint(app_path)
        if err:
            raise RuntimeError(
                f"Generated app.py failed py_compile twice. Last error:\n{err}\n"
                f"File saved at {app_path} for manual inspection."
            )

    return app_path


async def validate_and_fix_backend(
    analysis: ModelAnalysis,
    app_path: Path,
    env: dict,
    *,
    max_attempts: int | None = None,
) -> object:
    """Run `modal run` against the generated app. On failure, feed the error
    back to the codegen LLM along with the prior app.py and re-generate.

    Adaptive retry budget:
    - Standard models: 3 attempts.
    - Custom-stack models (is_custom_stack=True): 5 attempts — they need more
      iterations to research the right install path.
    - On attempts >= 3, the retry prompt switches mode: instead of "patch the
      previous code", it tells the LLM to ABANDON its current architecture and
      try a fundamentally different approach (different loader, different lib,
      or fall through to the graceful-fallback out_of_scope shape).
    """
    from .deployer import validate

    if max_attempts is None:
        max_attempts = 5 if analysis.is_custom_stack else 3

    last = None
    for attempt in range(1, max_attempts + 1):
        last = validate(app_path, env=env)
        if last.ok:
            return last
        prior_code = app_path.read_text()
        # On the third+ failure, tell the LLM to throw away its previous approach
        # and try something fundamentally different. Patching has been failing.
        force_different = attempt >= 3
        code = await _generate(
            analysis,
            retry_error=last.error or last.raw_output[-3000:],
            retry_stage="modal_run",
            prior_code=prior_code,
            attempt=attempt,
            force_different_approach=force_different,
        )
        app_path.write_text(code)
        if _lint(app_path):
            pass
    return last


async def fix_backend_after_live_check(
    analysis: ModelAnalysis,
    app_path: Path,
    env: dict,
    live_error: str,
    endpoint_url: str,
) -> object:
    """The deploy succeeded and `modal run` passed, but the live HTTP endpoint
    misbehaves (405, wrong shape, CORS). Feed the live error back to the
    codegen LLM and re-deploy. Returns the new DeployResult or None on failure.

    Up to 2 redeploy attempts on top of the existing modal-run retries.
    """
    from .deployer import deploy, validate, live_check

    for attempt in range(1, 3):
        prior_code = app_path.read_text()
        retry_msg = (
            f"The previous app.py deployed successfully and the @local_entrypoint "
            f"smoke test passed, but the live HTTP endpoint at {endpoint_url} "
            f"returned this error when POSTed a real request:\n\n{live_error}\n\n"
            f"This is almost always a routing convention bug (handler not at POST /), "
            f"a CORS preflight bug, or a request-shape mismatch. Fix it and re-emit."
        )
        code = await _generate(
            analysis,
            retry_error=retry_msg,
            retry_stage="live_http",
            prior_code=prior_code,
            attempt=attempt,
        )
        app_path.write_text(code)
        if _lint(app_path):
            continue
        # Re-validate via modal run before redeploying — cheaper than another deploy.
        v = validate(app_path, env=env)
        if not v.ok:
            continue
        # Re-deploy and re-test live.
        try:
            new_deploy = deploy(app_path, env=env)
        except Exception:
            continue
        from .deployer import smoke_payload_for
        payload = smoke_payload_for(analysis.pipeline_tag)
        new_live = live_check(new_deploy.endpoint_url, payload, timeout=180.0)
        if new_live.ok:
            return new_deploy
    return None


def generate_backend_sync(analysis: ModelAnalysis, out_dir: Path) -> Path:
    return anyio.run(generate_backend, analysis, out_dir)
