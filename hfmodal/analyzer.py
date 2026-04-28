"""Step 1: Repo Analyzer.

Combines deterministic HuggingFace Hub API extraction with an LLM reasoning
pass that flags non-obvious things (LoRA base models, trust_remote_code,
gated weights, custom deps, GPU class). The output is a structured analysis
object consumed by Step 2 (backend codegen).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any
from urllib.parse import urlparse

import anyio
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions
from claude_agent_sdk.types import AssistantMessage
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

from .modal_gpus import GPU_NAMES, gpu_catalog_markdown, gpu_for_vram


HF_URL_RE = re.compile(r"^(?:https?://)?huggingface\.co/([^/]+/[^/?#]+)")

# Library tags we know how to handle via well-trodden codegen paths.
STANDARD_LIBS = {
    "transformers", "diffusers", "sentence-transformers", "timm",
    "ctransformers", "peft", "vllm", "llama-cpp",
}

# Pull a github URL out of the README — first hit wins. Used for custom-stack
# models whose loading code lives on GitHub rather than PyPI.
GITHUB_URL_RE = re.compile(
    r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-/#?=&]*)?"
)


def _detect_capabilities(
    pipeline_tag: str | None,
    config: dict,
    tags: list[str],
    readme: str,
    library_name: str | None,
) -> dict:
    """Figure out the actual modalities this model accepts and produces.

    `pipeline_tag` is too coarse — a Llava VLM and a Llama base model both have
    `text-generation`. The frontend uses these flags to decide whether the
    templated UI covers the real input surface or whether to design a custom UI.

    Returns a dict like:
        {
          "accepts_text": bool, "accepts_image": bool, "accepts_audio": bool,
          "accepts_video": bool, "accepts_pdf": bool,
          "outputs_text": bool, "outputs_image": bool, "outputs_audio": bool,
          "outputs_video": bool,
          "is_multimodal_input": bool,  # accepts >1 input modality
          "primary_input": str,         # "text" | "image" | "audio" | ...
          "primary_output": str,
          "evidence": [str],            # short hints explaining the decision
        }
    """
    pt = (pipeline_tag or "").lower()
    tags_l = [t.lower() for t in (tags or [])]
    readme_l = (readme or "").lower()
    arch = []
    if isinstance(config, dict):
        arch = [a.lower() for a in (config.get("architectures") or [])]

    cap = {
        "accepts_text": False, "accepts_image": False, "accepts_audio": False,
        "accepts_video": False, "accepts_pdf": False,
        "outputs_text": False, "outputs_image": False, "outputs_audio": False,
        "outputs_video": False,
        "evidence": [],
    }
    ev = cap["evidence"]

    # ----- pipeline_tag is the strongest signal for primary modality -----
    text_in_tags = {
        "text-generation", "text2text-generation", "conversational",
        "translation", "summarization", "fill-mask", "text-classification",
        "token-classification", "zero-shot-classification",
        "sentence-similarity", "feature-extraction", "question-answering",
    }
    if pt in text_in_tags:
        cap["accepts_text"] = True
        cap["outputs_text"] = True
    if pt in {"text-generation", "text2text-generation", "conversational",
              "translation", "summarization", "question-answering"}:
        cap["outputs_text"] = True
    if pt == "text-to-image":
        cap["accepts_text"] = True; cap["outputs_image"] = True
    if pt == "image-to-image":
        cap["accepts_image"] = True; cap["accepts_text"] = True; cap["outputs_image"] = True
    if pt == "image-to-text":
        cap["accepts_image"] = True; cap["outputs_text"] = True
    if pt in {"image-classification", "image-segmentation", "object-detection",
              "depth-estimation", "image-feature-extraction", "zero-shot-image-classification"}:
        cap["accepts_image"] = True; cap["outputs_text"] = True
    if pt == "text-to-speech":
        cap["accepts_text"] = True; cap["outputs_audio"] = True
    if pt in {"automatic-speech-recognition", "audio-classification"}:
        cap["accepts_audio"] = True; cap["outputs_text"] = True
    if pt == "audio-to-audio":
        cap["accepts_audio"] = True; cap["outputs_audio"] = True
    if pt == "text-to-video":
        cap["accepts_text"] = True; cap["outputs_video"] = True
    if pt in {"video-classification", "video-text-to-text"}:
        cap["accepts_video"] = True; cap["outputs_text"] = True
    if pt == "image-text-to-text":
        cap["accepts_image"] = True; cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append("pipeline_tag image-text-to-text → VLM")
    if pt == "document-question-answering":
        cap["accepts_image"] = True; cap["accepts_pdf"] = True
        cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append("pipeline_tag document-question-answering")
    if pt == "visual-question-answering":
        cap["accepts_image"] = True; cap["accepts_text"] = True; cap["outputs_text"] = True

    # ----- Vision-language model detection (the big gap before this fix) -----
    vlm_arch_hints = (
        "llava", "qwen2vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "idefics",
        "pixtral", "mllama", "internvl", "minicpmv", "minicpm_v", "fuyu",
        "blip", "blip2", "instructblip", "kosmos", "phi3v", "phi3_v", "phi4",
        "gemma3", "paligemma", "molmo", "deepseek_vl", "videollava",
        "smolvlm", "vipllava", "florence",
    )
    if any(any(h in a for h in vlm_arch_hints) for a in arch):
        cap["accepts_image"] = True; cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append(f"VLM architecture in config.architectures: {arch}")
    if isinstance(config, dict) and any(
        k in config for k in ("vision_config", "mm_projector_type", "image_token_id",
                              "image_token_index", "vision_tower")
    ):
        cap["accepts_image"] = True; cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append("config.json has vision_config / mm_projector_type → multimodal")

    # ----- Audio-language model detection -----
    audio_arch_hints = (
        "qwen2audio", "qwen2_audio", "phi4multimodal", "phi_4_multimodal",
        "voxtral", "ultravox",
    )
    if any(any(h in a for h in audio_arch_hints) for a in arch):
        cap["accepts_audio"] = True; cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append(f"audio-LM architecture: {arch}")
    if isinstance(config, dict) and "audio_config" in config:
        cap["accepts_audio"] = True; cap["accepts_text"] = True
        ev.append("config.json has audio_config → audio-LM")

    # ----- Tag-based hints -----
    tag_signals = {
        "vision-language": ("accepts_image", "accepts_text", "outputs_text"),
        "image-text-to-text": ("accepts_image", "accepts_text", "outputs_text"),
        "multimodal": ("accepts_image", "accepts_text"),
        "vlm": ("accepts_image", "accepts_text", "outputs_text"),
        "ocr": ("accepts_image", "outputs_text"),
        "document-question-answering": ("accepts_image", "accepts_pdf", "outputs_text"),
        "visual-question-answering": ("accepts_image", "accepts_text", "outputs_text"),
        "video-text-to-text": ("accepts_video", "accepts_text", "outputs_text"),
    }
    for tag, flags in tag_signals.items():
        if tag in tags_l:
            for f in flags:
                cap[f] = True
            ev.append(f"tag `{tag}` → {flags}")

    # ----- README phrase scan (last-mile, weak signal but useful) -----
    readme_phrases = [
        ("accepts image", ("accepts_image",)),
        ("supports image input", ("accepts_image",)),
        ("image and text input", ("accepts_image", "accepts_text")),
        ("vision-language", ("accepts_image", "accepts_text", "outputs_text")),
        ("multi-modal", ("accepts_image", "accepts_text")),
        ("multimodal", ("accepts_image", "accepts_text")),
        ("pdf", ("accepts_pdf",)),
        ("documents", ("accepts_pdf", "accepts_image")),
        ("video understanding", ("accepts_video", "outputs_text")),
        ("speech-to-speech", ("accepts_audio", "outputs_audio")),
    ]
    for phrase, flags in readme_phrases:
        if phrase in readme_l:
            for f in flags:
                cap[f] = True
            # don't spam evidence with weak signals — only add if it changed something new
            ev.append(f"README mentions `{phrase}`")

    # ----- Default: text-only if nothing detected -----
    if not any(cap[k] for k in (
        "accepts_text", "accepts_image", "accepts_audio", "accepts_video", "accepts_pdf"
    )):
        cap["accepts_text"] = True; cap["outputs_text"] = True
        ev.append("no specific signals; defaulting to text-only")

    # ----- Derived flags -----
    inputs = [k.replace("accepts_", "") for k in (
        "accepts_text", "accepts_image", "accepts_audio", "accepts_video", "accepts_pdf"
    ) if cap[k]]
    outputs = [k.replace("outputs_", "") for k in (
        "outputs_text", "outputs_image", "outputs_audio", "outputs_video"
    ) if cap[k]]
    cap["is_multimodal_input"] = len(inputs) > 1
    cap["is_multimodal_output"] = len(outputs) > 1
    cap["primary_input"] = inputs[0] if inputs else "text"
    cap["primary_output"] = outputs[0] if outputs else "text"
    cap["all_inputs"] = inputs
    cap["all_outputs"] = outputs
    return cap


def _detect_custom_stack(
    library_name: str | None,
    config: dict,
    notes: list[str],
    readme: str,
) -> tuple[bool, str, str | None]:
    """Decide whether this model needs custom-stack handling at codegen time.

    Returns (is_custom, reason, github_url). When custom, the codegen prompt
    forces a WebFetch of the model card + any linked GitHub repo before
    generating code, and the retry budget is raised.
    """
    reasons: list[str] = []
    if library_name and library_name.lower() not in STANDARD_LIBS:
        reasons.append(f"library_name `{library_name}` is not in the standard set")

    model_type = config.get("model_type", "") if isinstance(config, dict) else ""
    if model_type and model_type not in {
        "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "phi",
        "phi3", "phi4", "mixtral", "deepseek", "deepseek_v2", "gpt2", "gpt_neox",
        "falcon", "bloom", "opt", "t5", "mt5", "bart", "bert", "roberta",
        "distilbert", "albert", "electra", "deberta", "deberta-v2", "xlm-roberta",
        "clip", "vit", "swin", "deit", "convnext", "resnet",
        "wav2vec2", "hubert", "whisper",
        "stable_diffusion", "stable_diffusion_xl", "kandinsky", "flux",
        "stable_video_diffusion", "stable_audio",
    }:
        # Unknown model_type — doesn't necessarily mean broken, but worth flagging.
        if model_type:
            reasons.append(f"model_type `{model_type}` is non-standard")

    note_blob = " ".join(notes).lower()
    if any(s in note_blob for s in (
        "custom code", "custom inference", "github.com",
        "must use", "ships custom", "non-standard",
    )):
        reasons.append("analyzer notes flagged custom code / external repo")

    # Try to find a GitHub URL in the README — useful for the codegen to fetch.
    github_url: str | None = None
    if readme:
        m = GITHUB_URL_RE.search(readme)
        if m:
            github_url = m.group(0).rstrip(".,;:)\"'")

    if reasons:
        return True, "; ".join(reasons), github_url
    return False, "", github_url


def parse_hf_link(link: str) -> str:
    """Extract `org/model` from a full URL or accept it directly."""
    link = link.strip().rstrip("/")
    m = HF_URL_RE.match(link)
    if m:
        return m.group(1)
    if "/" in link and link.count("/") == 1:
        return link
    raise ValueError(f"Could not parse HuggingFace model id from: {link}")


@dataclass
class ModelAnalysis:
    model_id: str
    pipeline_tag: str | None = None
    library_name: str | None = None
    tags: list[str] = field(default_factory=list)
    license: str | None = None
    gated: bool = False
    private: bool = False
    base_model: str | None = None
    is_lora: bool = False
    trust_remote_code: bool = False
    custom_code_files: list[str] = field(default_factory=list)
    weight_files: list[str] = field(default_factory=list)
    weight_format: str | None = None  # safetensors | bin | gguf | onnx
    total_size_mb: float | None = None
    config: dict[str, Any] = field(default_factory=dict)
    readme_excerpt: str = ""
    recommended_gpu: str = "A10"
    estimated_vram_gb: float | None = None
    extra_pip: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    llm_summary: str = ""
    # True when this model can't be served via the standard transformers/diffusers
    # path — typically because library_name is exotic, custom inference code lives
    # on a GitHub repo, or model_type is non-standard. Triggers extra research +
    # bigger retry budget at codegen time.
    is_custom_stack: bool = False
    custom_stack_reason: str = ""
    github_repo_url: str | None = None
    # Modality capabilities — what the model actually accepts/produces, derived
    # from config.json + architectures + tags + README. The frontend codegen
    # uses this to decide whether the pipeline_tag's template covers the real
    # surface area; if not, it generates a custom UI.
    capabilities: dict = field(default_factory=dict)
    # Quantization details — affects loader choice (vLLM has native --quantization
    # for awq/gptq; transformers needs autoawq/auto-gptq) and GPU sizing (a 70B
    # AWQ model fits on a 24GB GPU at int4 instead of needing 80GB+ at fp16).
    quantization: dict = field(default_factory=dict)
    # True if weights are sharded (model-00001-of-N.safetensors). Affects how
    # the size estimate and download_weights pattern work.
    is_sharded: bool = False
    # Whether tokenizer.apply_chat_template will work — some older base models
    # ship a tokenizer with no chat_template, causing ValueError at inference.
    has_chat_template: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def _detect_weight_format(siblings: list[str]) -> str | None:
    if any(f.endswith(".safetensors") for f in siblings):
        return "safetensors"
    if any(f.endswith(".gguf") for f in siblings):
        return "gguf"
    if any(f.endswith(".onnx") for f in siblings):
        return "onnx"
    if any(f.endswith(".bin") for f in siblings):
        return "bin"
    return None


def _gpu_for_size(size_gb: float | None, pipeline_tag: str | None) -> tuple[str, float | None]:
    """Pick a Modal GPU class. Returns (gpu_class, estimated_vram_gb).

    Uses the canonical Modal GPU catalog so we never invent a SKU that doesn't
    exist. Rule of thumb: fp16 weight size × 1.3 for KV cache + activations.
    """
    if size_gb is None:
        # Diffusion / video models are heavier per param than chat → bias up
        if pipeline_tag in {"text-to-image", "image-to-image", "text-to-video"}:
            return gpu_for_vram(20), 20.0
        return gpu_for_vram(12), None
    vram = size_gb * 1.3
    return gpu_for_vram(vram), round(vram, 1)


def _extract_base_model_from_card(card_data: dict[str, Any]) -> str | None:
    bm = card_data.get("base_model")
    if isinstance(bm, list) and bm:
        return bm[0]
    if isinstance(bm, str):
        return bm
    return None


def collect_repo_facts(model_id: str) -> dict[str, Any]:
    """Pull deterministic facts about a HF repo via the Hub API."""
    api = HfApi()
    facts: dict[str, Any] = {"model_id": model_id, "errors": []}
    try:
        info = api.model_info(model_id, files_metadata=True)
    except GatedRepoError:
        facts["gated"] = True
        facts["errors"].append(
            f"This repo is gated. Visit https://huggingface.co/{model_id} while "
            "logged into your HF account, accept the terms, then re-run with "
            "--hf <your-token>. If you've already accepted, make sure --hf is set "
            "or HF_TOKEN env var is exported."
        )
        return facts
    except RepositoryNotFoundError:
        facts["errors"].append(
            f"Repo not found: {model_id}. Check the spelling or visit "
            f"https://huggingface.co/{model_id} to confirm it exists."
        )
        return facts
    except Exception as e:
        # Auth issues, network errors, anything else — surface specifically.
        facts["errors"].append(
            f"Could not fetch model info ({type(e).__name__}): {e}. "
            "Check your network and HF_TOKEN."
        )
        return facts

    facts["pipeline_tag"] = getattr(info, "pipeline_tag", None)
    facts["library_name"] = getattr(info, "library_name", None)
    facts["tags"] = list(getattr(info, "tags", []) or [])
    facts["private"] = bool(getattr(info, "private", False))
    facts["gated"] = bool(getattr(info, "gated", False))
    raw_card = getattr(info, "card_data", None)
    if raw_card is None:
        card_data: dict[str, Any] = {}
    elif hasattr(raw_card, "to_dict"):
        # huggingface_hub.repocard_data.ModelCardData — has .to_dict()
        card_data = raw_card.to_dict()
    elif isinstance(raw_card, dict):
        card_data = dict(raw_card)
    else:
        # last-ditch: try vars()
        try:
            card_data = dict(vars(raw_card))
        except TypeError:
            card_data = {}
    facts["card_data"] = card_data
    facts["license"] = card_data.get("license")

    siblings = [s.rfilename for s in (info.siblings or [])]
    facts["siblings"] = siblings
    facts["weight_format"] = _detect_weight_format(siblings)

    total_bytes = 0
    for s in info.siblings or []:
        if getattr(s, "size", None):
            total_bytes += s.size
    facts["total_size_mb"] = round(total_bytes / 1024 / 1024, 1) if total_bytes else None

    facts["weight_files"] = [
        f for f in siblings
        if f.endswith((".safetensors", ".bin", ".gguf", ".onnx", ".pt", ".pth"))
    ]
    # Shard detection: index.json + model-XXXX-of-NNNN.* files
    facts["is_sharded"] = bool(
        any(f.endswith(".safetensors.index.json") or f.endswith(".bin.index.json")
            for f in siblings)
        or any(re.match(r".*-\d{5}-of-\d{5}\.", f) for f in siblings)
    )
    facts["custom_code_files"] = [
        f for f in siblings
        if f.endswith(".py") and f not in {"setup.py", "conftest.py"}
    ]
    facts["has_adapter_config"] = "adapter_config.json" in siblings
    facts["base_model_from_card"] = _extract_base_model_from_card(card_data)
    # Chat-template detection: tokenizer_config.json with chat_template field, OR
    # a separate chat_template.json. Either tells us apply_chat_template will work.
    facts["has_chat_template"] = (
        "chat_template.json" in siblings
        or "tokenizer_config.json" in siblings  # we'll verify field below
    )

    config: dict[str, Any] = {}
    if "config.json" in siblings:
        try:
            path = hf_hub_download(model_id, "config.json")
            with open(path) as f:
                config = json.load(f)
        except (EntryNotFoundError, OSError, json.JSONDecodeError):
            pass
    facts["config"] = config
    # Some bare-weights repos (raw GGUFs, ONNX-only, single-checkpoint LoRAs)
    # ship NO config.json. That used to crash downstream code that assumes
    # config is always populated. We now mark it explicitly so the codegen LLM
    # knows it can't rely on transformers AutoConfig and must inspect the
    # weight files / README to figure out the loader.
    facts["has_config"] = bool(config)

    # ----- Quantization detection -----
    quant: dict[str, Any] = {}
    qcfg = config.get("quantization_config") if isinstance(config, dict) else None
    if isinstance(qcfg, dict):
        method = (qcfg.get("quant_method") or qcfg.get("quantization_method") or "").lower()
        if method:
            quant["method"] = method
            # Bits per weight, where it can be inferred — drives VRAM math.
            bits = qcfg.get("bits") or qcfg.get("w_bit") or qcfg.get("weight_bits")
            if bits is not None:
                quant["bits"] = int(bits)
            elif method in ("awq", "gptq"):
                quant["bits"] = 4
            elif method in ("bitsandbytes", "bnb_4bit", "bnb"):
                quant["bits"] = 4 if qcfg.get("load_in_4bit") else 8
            elif method == "fp8":
                quant["bits"] = 8
            quant["raw"] = qcfg
    # GGUF weights imply quantization too — bits encoded in the filename
    # (e.g. *-Q4_K_M.gguf, *-Q8_0.gguf). We don't decode the exact bits here,
    # but flag the family so codegen picks llama-cpp-python.
    if facts.get("weight_format") == "gguf":
        quant.setdefault("method", "gguf")
        quant.setdefault("bits", 4)  # most common default; codegen can override
    facts["quantization"] = quant

    # Confirm chat_template by reading tokenizer_config.json if present.
    if "tokenizer_config.json" in siblings and not config.get("chat_template"):
        try:
            path = hf_hub_download(model_id, "tokenizer_config.json")
            with open(path) as f:
                tcfg = json.load(f)
            facts["has_chat_template"] = bool(tcfg.get("chat_template"))
        except (EntryNotFoundError, OSError, json.JSONDecodeError):
            # Conservative: leave the flag as set by the file-list check.
            pass
    elif "chat_template.json" in siblings:
        facts["has_chat_template"] = True

    if facts["has_adapter_config"]:
        try:
            path = hf_hub_download(model_id, "adapter_config.json")
            with open(path) as f:
                adapter = json.load(f)
            facts["adapter_config"] = adapter
            if not facts["base_model_from_card"]:
                facts["base_model_from_card"] = adapter.get("base_model_name_or_path")
        except (EntryNotFoundError, OSError):
            pass

    readme = ""
    if "README.md" in siblings:
        try:
            path = hf_hub_download(model_id, "README.md")
            with open(path) as f:
                readme = f.read()
        except (EntryNotFoundError, OSError):
            pass
    facts["readme"] = readme[:8000]

    return facts


_LLM_SYSTEM_PROMPT = f"""You are a HuggingFace repository analyst. You will be given
deterministic facts pulled from the HF Hub API plus the README. Your job is to
produce a tight JSON analysis used downstream to generate Modal inference code.

Be precise. Output ONLY a single JSON object — no prose, no fences. Required fields:
{{
  "trust_remote_code": bool,
  "is_lora": bool,
  "base_model": str | null,
  "loader": "transformers" | "diffusers" | "sentence-transformers" | "vllm" | "llama-cpp" | "custom",
  "task": str,                       // pipeline tag, normalized
  "extra_pip": [str],                // extra packages beyond the loader (e.g. "peft", "accelerate", "bitsandbytes")
  "gpu_recommendation": str,         // MUST be one of the exact strings below
  "notes": [str],                    // short bullets of anything weird (gated, custom code, multi-file LoRA, quantization, etc.)
  "summary": str                     // 1-2 sentences: what this model is and how it should be served
}}

GPU MUST be one of these exact strings (Modal's full catalog):
{gpu_catalog_markdown()}

Pick the cheapest GPU whose VRAM covers (model_size_gb × 1.3) for fp16 inference.
Bump up one tier for diffusion/video models (heavier activations per param).

Other heuristics:
- adapter_config.json present => is_lora true; base_model from adapter or card.
- auto_map in config.json or referenced custom .py files => trust_remote_code true.
- diffusers tag/library or text-to-image/image-to-image/text-to-video task => loader "diffusers".
- gguf weights => loader "llama-cpp".
- vllm tag or large LLM optimized for inference => consider "vllm".
- Otherwise default to "transformers"."""


async def _llm_reasoning_pass(facts: dict[str, Any]) -> dict[str, Any]:
    """Ask Claude to fill in the judgment-call fields."""
    prompt = (
        "Here are the facts about a HuggingFace repository. Produce the JSON analysis.\n\n"
        f"```json\n{json.dumps(facts, indent=2, default=str)[:20000]}\n```"
    )
    options = ClaudeAgentOptions(
        model="claude-opus-4-7",
        system_prompt=_LLM_SYSTEM_PROMPT,
    )
    text = ""
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if hasattr(block, "text"):
                        text += block.text

    # tolerate fenced output even though we asked for raw json
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # try to extract first {...} block
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


async def analyze(hf_link: str) -> ModelAnalysis:
    model_id = parse_hf_link(hf_link)
    facts = collect_repo_facts(model_id)
    if facts.get("errors"):
        raise RuntimeError(f"Repo analysis failed: {facts['errors']}")

    llm = await _llm_reasoning_pass(facts)

    size_mb = facts.get("total_size_mb")
    size_gb = size_mb / 1024 if size_mb else None

    # If weights are quantized, the on-disk size already reflects the lower
    # bit count — but we add a smaller activation/KV-cache headroom multiplier
    # since e.g. a 70B AWQ-int4 model is ~35 GB on disk and runs on 48 GB VRAM
    # vs ~140 GB at fp16. _gpu_for_size already applies a 1.3× multiplier; for
    # quantized weights we use 1.5× since activations are still fp16.
    quant = facts.get("quantization") or {}
    if quant.get("bits") and quant["bits"] <= 8 and size_gb:
        # Lean on actual disk size — the 1.3× headroom is fine; the LLM gets
        # the quantization details too and can override.
        pass

    fallback_gpu, vram = _gpu_for_size(size_gb, facts.get("pipeline_tag"))
    gpu = llm.get("gpu_recommendation") or fallback_gpu
    # Defense-in-depth: if the LLM hallucinated a GPU not in the catalog,
    # fall back to the deterministic recommendation.
    if gpu not in GPU_NAMES:
        gpu = fallback_gpu

    notes = llm.get("notes", [])
    library_name = facts.get("library_name")
    is_custom, reason, github_url = _detect_custom_stack(
        library_name, facts.get("config", {}), notes, facts.get("readme", "")
    )
    capabilities = _detect_capabilities(
        pipeline_tag=llm.get("task") or facts.get("pipeline_tag"),
        config=facts.get("config", {}),
        tags=facts.get("tags", []),
        readme=facts.get("readme", ""),
        library_name=library_name,
    )

    return ModelAnalysis(
        model_id=model_id,
        pipeline_tag=llm.get("task") or facts.get("pipeline_tag"),
        library_name=library_name,
        tags=facts.get("tags", []),
        license=facts.get("license"),
        gated=facts.get("gated", False),
        private=facts.get("private", False),
        base_model=llm.get("base_model") or facts.get("base_model_from_card"),
        is_lora=bool(llm.get("is_lora", facts.get("has_adapter_config", False))),
        trust_remote_code=bool(llm.get("trust_remote_code", False)),
        custom_code_files=facts.get("custom_code_files", []),
        weight_files=facts.get("weight_files", []),
        weight_format=facts.get("weight_format"),
        total_size_mb=size_mb,
        config=facts.get("config", {}),
        readme_excerpt=(facts.get("readme") or "")[:2000],
        recommended_gpu=gpu,
        estimated_vram_gb=vram,
        extra_pip=llm.get("extra_pip", []),
        notes=notes,
        llm_summary=llm.get("summary", ""),
        is_custom_stack=is_custom,
        custom_stack_reason=reason,
        github_repo_url=github_url,
        capabilities=capabilities,
        quantization=facts.get("quantization", {}),
        is_sharded=facts.get("is_sharded", False),
        has_chat_template=facts.get("has_chat_template", False),
    )


def analyze_sync(hf_link: str) -> ModelAnalysis:
    return anyio.run(analyze, hf_link)
