"""Runpod serverless VLM handler (Vision-Language Models).

Hosts a single chat-style vision-language model per worker and serves:
  * ``chat``         — OpenAI-style messages array with mixed text + image blocks
  * ``caption``      — short one-sentence caption (image-only input)
  * ``caption_long`` — 3-5 sentence detailed description (image-only input)
  * ``vqa``          — image + question (free-form answer)
  * ``grounding``    — image + "Where is the X?" — parses a bbox from the
                       answer when the model can express one (e.g. Qwen2-VL).
                       Falls back to free-form text otherwise.

Like :mod:`runpod-llm`, only **one** model is loaded per worker process and
swaps are refused — VLM weights are large and hold non-trivial CUDA state. The
target model is picked by ``VLM_MODEL`` at worker boot and validated against a
curated allow-list. Requests may specify ``model`` but it must match the loaded
one.

Multiple requests can be sent at once via ``input.requests = [...]``; each is
processed independently so a single bad image doesn't poison the batch.
"""

import base64
import io
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import runpod
except Exception:
    runpod = None

try:
    import requests as _requests
except Exception:
    _requests = None

try:
    import torch
except Exception:
    torch = None

try:
    import numpy as np
except Exception:
    np = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    from transformers import (
        AutoModelForVision2Seq,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
except Exception:
    AutoModelForVision2Seq = None
    AutoProcessor = None
    AutoTokenizer = None
    BitsAndBytesConfig = None

try:
    from qwen_vl_utils import process_vision_info
except Exception:
    process_vision_info = None




ALLOWED_MODELS: Dict[str, Dict[str, Any]] = {
    "llava-hf/llava-1.5-7b-hf": {
        "label": "LLaVA 1.5 7B",
        "family": "llava",
        "vram_gb": 16,
        "supports_grounding": False,
        "license": "LLaMA 2 Community + LLaVA",
    },
    "llava-hf/llava-1.5-13b-hf": {
        "label": "LLaVA 1.5 13B",
        "family": "llava",
        "vram_gb": 28,
        "supports_grounding": False,
        "license": "LLaMA 2 Community + LLaVA",
    },
    "llava-hf/llava-v1.6-mistral-7b-hf": {
        "label": "LLaVA-Next (1.6) Mistral 7B",
        "family": "llava-next",
        "vram_gb": 18,
        "supports_grounding": False,
        "license": "Apache-2.0 (Mistral) + LLaVA",
    },
    "Qwen/Qwen2-VL-7B-Instruct": {
        "label": "Qwen2-VL 7B Instruct",
        "family": "qwen2-vl",
        "vram_gb": 18,
        "supports_grounding": True,
        "license": "Tongyi Qianwen",
    },
    "Qwen/Qwen2-VL-2B-Instruct": {
        "label": "Qwen2-VL 2B Instruct",
        "family": "qwen2-vl",
        "vram_gb": 8,
        "supports_grounding": True,
        "license": "Apache-2.0",
    },
    "openbmb/MiniCPM-V-2_6": {
        "label": "MiniCPM-V 2.6 (8B)",
        "family": "minicpm-v",
        "vram_gb": 18,
        "supports_grounding": False,
        "license": "Apache-2.0 (weights) / OpenBMB",
    },
    "microsoft/Phi-3-vision-128k-instruct": {
        "label": "Phi-3 Vision 128k Instruct",
        "family": "phi3-vision",
        "vram_gb": 12,
        "supports_grounding": False,
        "license": "MIT",
    },
    "OpenGVLab/InternVL2-8B": {
        "label": "InternVL2 8B",
        "family": "internvl",
        "vram_gb": 20,
        "supports_grounding": False,
        "license": "MIT (weights) / InternVL",
    },
}


DEFAULT_MODEL = "Qwen/Qwen2-VL-2B-Instruct"




_MODEL_INSTANCE: Optional[Tuple[str, Any, Any]] = None


def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v is not None and v != "" else default


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def _resolve_model_name(requested: Optional[str]) -> str:
    """Resolve which model is required.

    Priority: explicit per-request value > env > default. Either must be in the
    curated allow-list; bypass via ``VLM_ALLOW_ANY=true``.
    """
    allow_any = _env_bool("VLM_ALLOW_ANY", False)
    if requested:
        if not allow_any and requested not in ALLOWED_MODELS:
            raise ValueError(
                f"model '{requested}' is not in the curated allow-list. "
                f"Allowed: {sorted(ALLOWED_MODELS)} "
                f"(or set VLM_ALLOW_ANY=true to bypass)."
            )
        return requested
    env_model = _env_str("VLM_MODEL", DEFAULT_MODEL)
    if not allow_any and env_model not in ALLOWED_MODELS:
        raise ValueError(
            f"VLM_MODEL env '{env_model}' is not in the allow-list. "
            f"Allowed: {sorted(ALLOWED_MODELS)} "
            f"(or set VLM_ALLOW_ANY=true to bypass)."
        )
    return env_model


def _model_family(name: str) -> str:
    """Look up the chat-template family for ``name`` (e.g. ``qwen2-vl``).

    Unknown names fall back to ``generic`` which uses the processor's chat
    template directly without per-family massaging.
    """
    meta = ALLOWED_MODELS.get(name)
    if meta:
        return str(meta.get("family", "generic"))
    return "generic"


def _build_quantization_config(quantize: str) -> Any:
    """Translate ``"none"|"4bit"|"8bit"`` into a ``BitsAndBytesConfig`` or None."""
    q = (quantize or "none").lower()
    if q in ("none", "", "fp16", "bf16", "fp32"):
        return None
    if BitsAndBytesConfig is None:
        raise RuntimeError(
            "bitsandbytes/BitsAndBytesConfig is not available; cannot quantize."
        )
    if q == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, "float16", None) if torch else None,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    if q == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"unknown quantize '{quantize}' (use 'none' | '4bit' | '8bit')")


def _resolve_torch_dtype():
    """Pick a default dtype for non-quantized loading."""
    if torch is None:
        return None
    pref = _env_str("VLM_DTYPE", "auto").lower()
    if pref == "fp16":
        return torch.float16
    if pref == "bf16":
        return torch.bfloat16
    if pref == "fp32":
        return torch.float32
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    return torch.float32


def get_model(
    requested_model: Optional[str] = None,
    quantize: Optional[str] = None,
) -> Tuple[str, Any, Any]:
    """Return the cached ``(name, model, processor)`` triple.

    Raises if a different model is requested than the one already loaded.
    """
    global _MODEL_INSTANCE
    name = _resolve_model_name(requested_model)

    if _MODEL_INSTANCE is not None:
        loaded_name = _MODEL_INSTANCE[0]
        if name != loaded_name:
            raise RuntimeError(
                f"This worker is bound to model '{loaded_name}'. "
                f"VLM workers cannot swap models at runtime — restart the "
                f"worker with VLM_MODEL='{name}' to load a different model."
            )
        return _MODEL_INSTANCE

    if AutoModelForVision2Seq is None or AutoProcessor is None:
        raise RuntimeError(
            "transformers is not installed; cannot construct a VLM."
        )

    quant_str = quantize if quantize is not None else _env_str("VLM_QUANTIZE", "none")
    quant_cfg = _build_quantization_config(quant_str)

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": _env_bool("VLM_TRUST_REMOTE_CODE", True),
    }
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg
    else:
        dtype = _resolve_torch_dtype()
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype
    load_kwargs["device_map"] = _env_str("VLM_DEVICE_MAP", "auto")

    model = AutoModelForVision2Seq.from_pretrained(name, **load_kwargs)
    processor = AutoProcessor.from_pretrained(
        name, trust_remote_code=load_kwargs["trust_remote_code"]
    )
    _set_inference_mode(model)
    _MODEL_INSTANCE = (name, model, processor)
    return _MODEL_INSTANCE


def _set_inference_mode(model) -> None:
    fn = getattr(model, "eval", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass




_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def download_bytes(url: str, timeout: int = 60) -> bytes:
    if _requests is None:
        raise RuntimeError("requests is required to fetch image URLs")
    resp = _requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def decode_image_b64(s: str) -> bytes:
    """Decode raw base64 or data URI into image bytes."""
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def _resolve_image_spec(spec: Any) -> bytes:
    """Resolve a single image spec into raw bytes.

    Accepted forms:
      * ``"http(s)://..."``                       — fetched
      * ``"data:image/...;base64,..."``           — decoded
      * raw base64 string                         — decoded
      * ``{"type": "url", "data": "..."}``        — fetched
      * ``{"type": "b64", "data": "..."}``        — decoded
      * ``{"url": "..."}``                        — fetched (OpenAI shape)
      * ``{"image_url": {"url": "..."}}``         — fetched (OpenAI shape)
      * ``{"image": "..."}``                      — recurse (legacy)
      * ``{"bytes": b"..."}``                     — passthrough
    """
    if isinstance(spec, (bytes, bytearray)):
        return bytes(spec)
    if isinstance(spec, str):
        s = spec.strip()
        if s.startswith(("http://", "https://")):
            return download_bytes(s)
        if s.startswith("data:"):
            return decode_image_b64(s)
        return decode_image_b64(s)
    if isinstance(spec, dict):
        if "bytes" in spec and isinstance(spec["bytes"], (bytes, bytearray)):
            return bytes(spec["bytes"])
        if "image_url" in spec:
            iu = spec["image_url"]
            if isinstance(iu, dict) and isinstance(iu.get("url"), str):
                return _resolve_image_spec(iu["url"])
            if isinstance(iu, str):
                return _resolve_image_spec(iu)
        if "url" in spec and isinstance(spec["url"], str):
            return _resolve_image_spec(spec["url"])
        if "image" in spec:
            return _resolve_image_spec(spec["image"])
        t = spec.get("type")
        data = spec.get("data")
        if t == "url" and isinstance(data, str):
            return download_bytes(data)
        if t == "b64" and isinstance(data, str):
            return decode_image_b64(data)
        if t == "image_url":
            return _resolve_image_spec(data or spec.get("image_url"))
    raise ValueError(f"unsupported image spec: {type(spec).__name__}")


def _to_pil(image_bytes: bytes):
    """Decode image bytes to a PIL ``Image`` in RGB mode."""
    if Image is None:
        raise RuntimeError("Pillow is required for image processing")
    im = Image.open(io.BytesIO(image_bytes))
    return im.convert("RGB")


def _resolve_image_list(specs: List[Any]) -> List[Any]:
    """Resolve a list of image specs to PIL Images. Raises on first failure."""
    pil_images = []
    for i, s in enumerate(specs):
        try:
            b = _resolve_image_spec(s)
            pil_images.append(_to_pil(b))
        except Exception as e:
            raise ValueError(f"image[{i}] failed: {e}") from e
    return pil_images




def _extract_blocks(content: Any) -> Tuple[List[str], List[Any]]:
    """Walk an OpenAI-style ``content`` field and return (text_parts, image_specs).

    ``content`` can be:
      * a plain string                                       → returned as one text
      * a list of dicts                                      → walked block-by-block
      * a list of strings                                    → each becomes a text part
    Image blocks may be ``{"type":"image","image": ...}``,
    ``{"type":"image_url", "image_url": {...}}``,
    ``{"type":"input_image", "image_url": ...}``.
    """
    texts: List[str] = []
    images: List[Any] = []
    if content is None:
        return texts, images
    if isinstance(content, str):
        texts.append(content)
        return texts, images
    if not isinstance(content, list):
        texts.append(str(content))
        return texts, images
    for block in content:
        if isinstance(block, str):
            texts.append(block)
            continue
        if not isinstance(block, dict):
            texts.append(str(block))
            continue
        t = block.get("type")
        if t in (None, "text"):
            txt = block.get("text") or block.get("content") or ""
            if txt:
                texts.append(str(txt))
            continue
        if t in ("image", "image_url", "input_image"):
            spec = block.get("image_url") or block.get("image") or block
            images.append(spec)
            continue
        for k in ("text", "content"):
            if k in block:
                texts.append(str(block[k]))
                break
    return texts, images


def _normalize_messages(messages: Any) -> List[Dict[str, Any]]:
    """Validate and parse the incoming messages into a uniform internal shape.

    Each output message is ``{"role": str, "text_parts": [...],
    "image_specs": [...], "raw_content": <original>}``.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] is not an object")
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"messages[{i}].role invalid: {role!r}")
        texts, images = _extract_blocks(m.get("content"))
        out.append(
            {
                "role": role,
                "text_parts": texts,
                "image_specs": images,
                "raw_content": m.get("content"),
            }
        )
    return out




def _build_chat_template_messages(
    norm_messages: List[Dict[str, Any]],
    family: str,
    image_count: int,
) -> List[Dict[str, Any]]:
    """Reshape our internal messages into the per-family template input.

    Each family expects a slightly different content shape; the processor's
    ``apply_chat_template`` then folds in the image-placeholder tokens.
    """
    out: List[Dict[str, Any]] = []
    for m in norm_messages:
        text = "\n".join(t for t in m["text_parts"] if t).strip()
        n_img = len(m["image_specs"])
        if family == "qwen2-vl":
            blocks: List[Dict[str, Any]] = []
            for spec in m["image_specs"]:
                blocks.append({"type": "image", "image": spec})
            if text:
                blocks.append({"type": "text", "text": text})
            out.append({"role": m["role"], "content": blocks or text})
            continue
        if family == "llava-next":
            blocks = []
            for _spec in m["image_specs"]:
                blocks.append({"type": "image"})
            if text:
                blocks.append({"type": "text", "text": text})
            out.append({"role": m["role"], "content": blocks or text})
            continue
        if family == "llava":
            prefix = "<image>\n" * n_img
            out.append({"role": m["role"], "content": (prefix + text).strip()})
            continue
        if family == "phi3-vision":
            already_used = sum(
                len(p["image_specs"]) for p in norm_messages[: norm_messages.index(m)]
            )
            tags = "".join(
                f"<|image_{already_used + i + 1}|>\n" for i in range(n_img)
            )
            out.append({"role": m["role"], "content": (tags + text).strip()})
            continue
        if family == "minicpm-v":
            blocks = []
            for _spec in m["image_specs"]:
                blocks.append({"type": "image"})
            if text:
                blocks.append({"type": "text", "text": text})
            out.append({"role": m["role"], "content": blocks or text})
            continue
        if family == "internvl":
            prefix = "<image>\n" * n_img
            out.append({"role": m["role"], "content": (prefix + text).strip()})
            continue
        out.append({"role": m["role"], "content": text})
    return out


def _apply_chat_template(processor: Any, template_messages: List[Dict[str, Any]]) -> str:
    """Render messages → prompt string via the processor's chat template.

    Falls back to a simple OpenAI-style concatenation when no template is set.
    """
    fn = getattr(processor, "apply_chat_template", None)
    if callable(fn):
        try:
            return fn(
                template_messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(
                template_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    parts: List[str] = []
    for m in template_messages:
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
        parts.append(f"<|{m.get('role','user')}|>\n{c}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)




_CAPTION_PROMPT = "Describe this image in one sentence."
_CAPTION_LONG_PROMPT = (
    "Describe this image in detail, in 3-5 sentences. Mention key objects, "
    "colors, layout, and any notable context."
)
_VQA_DEFAULT_PROMPT = "Answer the following question about the image."


def _collect_task_images(inp: Dict[str, Any]) -> List[Any]:
    """Pull images for non-chat tasks from a variety of accepted shapes."""
    items: List[Any] = []
    image = inp.get("image")
    if image is not None:
        items.append(image)
    image_url = inp.get("image_url")
    if isinstance(image_url, str) and image_url:
        items.append(image_url)
    elif isinstance(image_url, dict):
        items.append(image_url)
    image_b64 = inp.get("image_b64")
    if isinstance(image_b64, str) and image_b64:
        items.append({"type": "b64", "data": image_b64})
    images = inp.get("images")
    if isinstance(images, list):
        items.extend(images)
    elif images is not None:
        items.append(images)
    image_urls = inp.get("image_urls")
    if isinstance(image_urls, list):
        for u in image_urls:
            if isinstance(u, str) and u:
                items.append(u)
    return items


def _synthesize_chat_messages(
    task: str, req: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Turn a non-chat task into the equivalent OpenAI-style messages array.

    The synthesized messages always have exactly one ``user`` turn and use
    image blocks identical to chat mode.
    """
    image_items = _collect_task_images(req)
    if not image_items:
        raise ValueError(f"task '{task}' requires at least one image")
    image_blocks = [
        {"type": "image_url", "image_url": {"url": s} if isinstance(s, str) else s}
        for s in image_items
    ]
    if task == "caption":
        prompt = req.get("prompt") or _CAPTION_PROMPT
    elif task == "caption_long":
        prompt = req.get("prompt") or _CAPTION_LONG_PROMPT
    elif task == "vqa":
        question = req.get("question") or req.get("prompt")
        if not question:
            raise ValueError("task 'vqa' requires a 'question' (or 'prompt')")
        prompt = f"{_VQA_DEFAULT_PROMPT}\n\nQuestion: {question}"
    elif task == "grounding":
        target = req.get("target") or req.get("query") or req.get("question")
        if not target:
            raise ValueError(
                "task 'grounding' requires 'target' (or 'query'/'question')"
            )
        prompt = (
            f"Locate the {target} in the image. Reply with the bounding box "
            "as [x1, y1, x2, y2] in pixel coordinates, then a short sentence "
            "describing what is found."
        )
    else:
        raise ValueError(f"unknown task '{task}'")
    content = [{"type": "text", "text": prompt}] + image_blocks
    return [{"role": "user", "content": content}]




def _processor_call(
    processor: Any,
    prompt: str,
    pil_images: List[Any],
    family: str,
    template_messages: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """Build a model-ready inputs dict from a prompt + image list.

    Different VLM processors have slightly different call signatures. We try
    the common ones in a sensible order. For Qwen2-VL we prefer the
    ``qwen_vl_utils.process_vision_info`` helper when present.
    """
    text_kw = "text"
    image_kw = "images"
    extras: Dict[str, Any] = {}

    if family == "qwen2-vl" and process_vision_info is not None and template_messages:
        try:
            image_inputs, video_inputs = process_vision_info(template_messages)
            kwargs = {
                "text": [prompt],
                "padding": True,
                "return_tensors": "pt",
            }
            if image_inputs:
                kwargs["images"] = image_inputs
            if video_inputs:
                kwargs["videos"] = video_inputs
            return processor(**kwargs)
        except Exception:
            pass

    images_arg: Any = pil_images if pil_images else None
    if family in ("llava", "llava-next", "internvl", "minicpm-v", "phi3-vision"):
        if pil_images and len(pil_images) == 1:
            images_arg = pil_images[0]
    try:
        return processor(
            text=prompt,
            images=images_arg,
            return_tensors="pt",
            padding=True,
            **extras,
        )
    except TypeError:
        try:
            return processor(images_arg, prompt, return_tensors="pt")
        except Exception as e:
            raise RuntimeError(f"processor call failed: {e}") from e


def _move_inputs(inputs: Any, model: Any) -> Any:
    """Best-effort move of processor outputs onto the model's device."""
    device = getattr(model, "device", None)
    if device is None:
        return inputs
    try:
        if hasattr(inputs, "to") and callable(inputs.to):
            try:
                return inputs.to(device)
            except Exception:
                pass
        if isinstance(inputs, dict):
            new = {}
            for k, v in inputs.items():
                if hasattr(v, "to") and callable(v.to):
                    try:
                        new[k] = v.to(device)
                    except Exception:
                        new[k] = v
                else:
                    new[k] = v
            return new
    except Exception:
        pass
    return inputs


def _generate(
    model: Any,
    inputs: Any,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    extra: Optional[Dict[str, Any]] = None,
):
    """Wrap ``model.generate`` with the sampling settings we care about."""
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
    if extra:
        gen_kwargs.update(extra)

    if torch is not None:
        no_grad = getattr(torch, "no_grad", None) or getattr(torch, "inference_mode", None)
        if callable(no_grad):
            with no_grad():
                if isinstance(inputs, dict):
                    return model.generate(**inputs, **gen_kwargs)
                return model.generate(inputs, **gen_kwargs)
    if isinstance(inputs, dict):
        return model.generate(**inputs, **gen_kwargs)
    return model.generate(inputs, **gen_kwargs)


def _decode_tokens(processor: Any, token_ids: Any, prompt_token_len: int) -> str:
    """Decode generated tokens, stripping the prompt prefix if present."""
    try:
        row = token_ids[0]
    except Exception:
        row = token_ids

    sliced = row
    try:
        if prompt_token_len > 0:
            sliced = row[prompt_token_len:]
    except Exception:
        sliced = row

    tok = getattr(processor, "tokenizer", processor)
    decode = getattr(tok, "decode", None) or getattr(processor, "decode", None)
    batch_decode = (
        getattr(tok, "batch_decode", None) or getattr(processor, "batch_decode", None)
    )
    if callable(batch_decode):
        try:
            try:
                texts = batch_decode([sliced], skip_special_tokens=True)
            except Exception:
                texts = batch_decode(sliced, skip_special_tokens=True)
            if isinstance(texts, list) and texts:
                return str(texts[0])
        except Exception:
            pass
    if callable(decode):
        try:
            return str(decode(sliced, skip_special_tokens=True))
        except Exception:
            try:
                return str(decode(sliced))
            except Exception:
                pass
    return str(sliced)


def _input_token_length(inputs: Any) -> int:
    """Return the prompt token length (used for stripping during decode)."""
    try:
        ids = None
        if isinstance(inputs, dict):
            ids = inputs.get("input_ids")
        else:
            ids = getattr(inputs, "input_ids", None)
        if ids is None:
            return 0
        shape = getattr(ids, "shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[-1])
        return int(len(ids))
    except Exception:
        return 0




_BBOX_PATTERNS = [
    re.compile(
        r'"\s*(?:bbox|box|bounding_box)\s*"\s*:\s*\[\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*\]',
        re.IGNORECASE,
    ),
    re.compile(
        r'\[\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*\]'
    ),
    re.compile(
        r'\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*,?\s*'
        r'\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)'
    ),
    re.compile(
        r'(?<!\d)([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)\s*,\s*'
        r'([-+]?\d+(?:\.\d+)?)(?!\d)'
    ),
]


def parse_bbox(text: str) -> Optional[List[float]]:
    """Return [x1, y1, x2, y2] parsed from ``text`` if any pattern matches."""
    if not isinstance(text, str) or not text:
        return None
    for pat in _BBOX_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                vals = [float(m.group(i)) for i in range(1, 5)]
            except Exception:
                continue
            x1, y1, x2, y2 = vals
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            return [x1, y1, x2, y2]
    return None




_VALID_TASKS = {"chat", "caption", "caption_long", "vqa", "grounding"}


def _prepare_messages_for_request(
    task: str, req: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Build a uniform OpenAI-style messages array for any task."""
    if task == "chat":
        messages = req.get("messages")
        if not messages:
            raise ValueError("task 'chat' requires 'messages'")
        return messages
    return _synthesize_chat_messages(task, req)


def process_one(
    req: Dict[str, Any],
    model: Any,
    processor: Any,
    model_name: str,
) -> Dict[str, Any]:
    """Run a single request and return its response payload (or error dict)."""
    task = (req.get("task") or "chat").lower()
    if task not in _VALID_TASKS:
        return {
            "error": f"unknown task '{task}' (valid: {sorted(_VALID_TASKS)})",
            "model": model_name,
        }

    try:
        raw_messages = _prepare_messages_for_request(task, req)
    except Exception as e:
        return {"error": str(e), "model": model_name, "task": task}

    try:
        norm = _normalize_messages(raw_messages)
    except Exception as e:
        return {"error": str(e), "model": model_name, "task": task}

    all_image_specs: List[Any] = []
    for m in norm:
        all_image_specs.extend(m["image_specs"])

    batch_images = bool(req.get("batch_images", False))
    try:
        pil_images = _resolve_image_list(all_image_specs)
    except Exception as e:
        return {"error": str(e), "model": model_name, "task": task}

    family = _model_family(model_name)
    template_messages = _build_chat_template_messages(
        norm, family, image_count=len(pil_images)
    )

    try:
        prompt = _apply_chat_template(processor, template_messages)
    except Exception as e:
        return {
            "error": f"chat template failed: {e}",
            "model": model_name,
            "task": task,
        }

    try:
        inputs = _processor_call(
            processor,
            prompt,
            pil_images,
            family,
            template_messages=template_messages,
        )
    except Exception as e:
        return {
            "error": f"processor failed: {e}",
            "model": model_name,
            "task": task,
        }

    inputs = _move_inputs(inputs, model)

    max_new_tokens = int(req.get("max_new_tokens", req.get("max_tokens", 256)))
    temperature = float(req.get("temperature", 0.0))
    top_p = float(req.get("top_p", 1.0))
    do_sample = bool(
        req.get("do_sample", False if temperature <= 0.0 else True)
    )

    prompt_token_len = _input_token_length(inputs)

    try:
        gen = _generate(
            model, inputs, max_new_tokens, temperature, top_p, do_sample
        )
    except Exception as e:
        return {
            "error": f"generation failed: {e}",
            "model": model_name,
            "task": task,
        }

    text = _decode_tokens(processor, gen, prompt_token_len).strip()

    try:
        gen_len = 0
        try:
            shape = getattr(gen, "shape", None)
            if shape is not None and len(shape) >= 2:
                gen_len = int(shape[-1]) - int(prompt_token_len)
        except Exception:
            gen_len = 0
        if gen_len >= max_new_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"
    except Exception:
        finish_reason = "stop"

    out: Dict[str, Any] = {
        "response": text,
        "model": model_name,
        "task": task,
        "image_count": len(pil_images),
        "finish_reason": finish_reason,
    }
    if batch_images:
        out["batch_images"] = True

    if task == "grounding":
        bbox = parse_bbox(text)
        if bbox is not None:
            out["bbox"] = bbox
        else:
            out["bbox"] = None
            out["bbox_warning"] = (
                "could not parse bounding box from model response"
            )
        meta = ALLOWED_MODELS.get(model_name, {})
        out["supports_grounding"] = bool(meta.get("supports_grounding", False))

    return out




def _coerce_request_list(
    inp: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return ``(requests_list, is_batched)``.

    ``is_batched`` controls response shape — when true the response wraps the
    individual results in a ``results`` key.
    """
    if isinstance(inp.get("requests"), list) and inp["requests"]:
        out: List[Dict[str, Any]] = []
        for r in inp["requests"]:
            if not isinstance(r, dict):
                raise ValueError("each item in 'requests' must be an object")
            out.append(r)
        return out, True
    return [inp], False


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    try:
        requests_list, is_batched = _coerce_request_list(inp)
    except Exception as e:
        return {"error": str(e)}

    requested_models = {r.get("model") for r in requests_list if r.get("model")}
    if len(requested_models) > 1:
        return {
            "error": (
                "All requests in a batch must target the same model; "
                f"received: {sorted(requested_models)}."
            )
        }
    requested_model = next(iter(requested_models), None)

    quantize = inp.get("quantize") or _env_str("VLM_QUANTIZE", "none")

    try:
        model_name, model, processor = get_model(
            requested_model, quantize=quantize
        )
    except Exception as e:
        return {"error": str(e)}

    results: List[Dict[str, Any]] = []
    for r in requests_list:
        try:
            results.append(process_one(r, model, processor, model_name))
        except Exception as e:
            results.append({"error": str(e), "model": model_name})

    if is_batched:
        return {
            "model": model_name,
            "count": len(results),
            "results": results,
            "id": f"vlm-{int(time.time() * 1000)}",
        }
    return results[0]




if __name__ == "__main__":
    if runpod is not None:
        runpod.serverless.start({"handler": handler})
