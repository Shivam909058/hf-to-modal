# Testing hf-to-modal

## What can be tested without credentials

The smoke test suite (`tests/test_smoke.py`) exercises everything that doesn't need
Modal tokens or Claude Code:

- HF link parsing
- Live HF Hub metadata pull against [`sshleifer/tiny-gpt2`](https://huggingface.co/sshleifer/tiny-gpt2)
- Modal deploy URL regex on a captured `modal deploy` stdout sample
- Every UI template renders with all placeholders filled
- Generated `frontend_app.py` compiles even with adversarial HTML (triple quotes, backslashes, CSS braces, unicode)
- Banner renders and produces gradient-colored output

Run it:

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python tests/test_smoke.py
```

Expected output: `6/6 passed`.

## Recommended test models for end-to-end runs

**Start here: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`** — 2.1 GB, real chat model, public, picks T4 ($0.59/hr) automatically. Full deploy in ~3-5 minutes. Produces coherent chat output.

Other options ranked by size:

| Model | Size | Pipeline | Why |
|---|---|---|---|
| **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** ⭐ | 2.1 GB | text-generation | **Recommended starter.** Real chat, smallest credible model, T4-class. |
| `sshleifer/tiny-gpt2` | 4.5 MB | text-generation | Plumbing-only test. Output is gibberish (4-layer toy) but proves the pipeline runs. Cheapest. |
| `distilgpt2` | 330 MB | text-generation | Lighter than TinyLlama, decent completions, T4. |
| `prajjwal1/bert-tiny` | 17 MB | fill-mask | Exercises the **`--custom-ui` path** — no built-in template for fill-mask, so the LLM authors a UI from scratch. |
| `openai/whisper-tiny` | 150 MB | automatic-speech-recognition | Mic-recorder template; T4. |
| `stabilityai/sd-turbo` | 5 GB | text-to-image | 1-step diffusion = fast inference; uses A10/L4. Slower first deploy (image build + 5GB download). |

**Suggested progression:** TinyLlama → bert-tiny (`--custom-ui`) → sd-turbo. Each one stresses a different path through the pipeline.

## Running an end-to-end deploy

Prerequisites:
1. **Claude Code installed locally** — `claude-agent-sdk` shells out to it. Install from https://claude.ai/code.
2. **Modal tokens.** Either:
   - Run `modal token new` once (writes `~/.modal.toml`, picked up automatically), OR
   - Set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` env vars, OR
   - Pass `--modal-token-id` / `--modal-token-secret` flags.

   If none of the above are set, the CLI prompts you interactively.

```bash
# Recommended first run — small chat model, ~3-5 min, T4
hf-to-modal TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Force the LLM-authored UI path (no built-in template for fill-mask)
hf-to-modal --custom-ui prajjwal1/bert-tiny

# Skip the UI deploy if you only want the backend
hf-to-modal --no-frontend openai/whisper-tiny

# Different banner palette
hf-to-modal --palette aurora distilgpt2
```

When it succeeds you'll see two URLs at the end:
- a **backend** API URL (raw POST endpoint)
- a **frontend** URL (interactive demo) — open in a browser

## What each step does

| Step | What runs | Failure mode | Recovery |
|---|---|---|---|
| 1. Analyze | HF Hub API + LLM | Gated/private repo | Pass `--hf-token` + accept terms on huggingface.co |
| 2. Backend codegen | Claude with Modal-docs WebSearch | Bad Python | Auto-retry once with `py_compile` error fed back |
| 3. Validate | `modal run app.py` | Model fails to load / endpoint errors | Auto-retry once with the Modal traceback fed to codegen |
| 4. Deploy | `modal deploy app.py` | Network / capacity | Currently aborts; you can re-run `modal deploy` manually |
| 5. Frontend codegen | Claude (template fill OR full UI synth) + `modal deploy` | Bad HTML | Placeholder fallbacks prevent total failure; LLM-authored fallback when no template matches |

## Troubleshooting

- **"Modal credentials missing"** — set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (or pass `--modal-token-id` / `--modal-token-secret`).
- **"Generated app.py failed py_compile twice"** — the codegen LLM produced invalid Python and the auto-retry didn't fix it. The bad file is saved in the workdir for inspection. Re-run, possibly with a different model.
- **`modal deploy` fails with "Repository is gated"** — pass `--hf-token` (or set `HF_TOKEN`) and accept the model's terms on huggingface.co first.
- **"Repo analysis failed: ['repo is gated...']"** — same as above, surfaces earlier.
- **Frontend deploy succeeds but the demo can't reach the backend** — almost always a CORS issue. Open the browser devtools, check the network tab. The generated `app.py` is supposed to set `Access-Control-Allow-Origin: *`; if it didn't, edit `app.py` and re-`modal deploy` it.
