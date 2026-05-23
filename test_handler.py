"""CPU-runnable test suite for ``handler.py``.

All heavyweight imports (``transformers``, ``torch``, ``qwen_vl_utils``,
``bitsandbytes``) are stubbed via ``sys.modules`` injection BEFORE we import
the handler module so it loads cleanly on machines without a GPU and without
the model weights.

The fake processor renders chat templates into a deterministic prompt string,
returns a dict of fake tensors for ``processor(text=, images=)``, and decodes
generated token ids into a synthetic ``"Mock VLM answer about <N> image(s)"``
string.

Run::

    python3 test_handler.py
"""

from __future__ import annotations

import base64
import io
import os as _bootstrap_os
import sys
import threading
import traceback
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple

for _k in ("NO_PROXY", "no_proxy"):
    _existing = _bootstrap_os.environ.get(_k, "")
    if "127.0.0.1" not in _existing:
        _bootstrap_os.environ[_k] = (
            _existing + ("," if _existing else "") + "127.0.0.1,localhost"
        )




def _install_stubs() -> Dict[str, Any]:
    refs: Dict[str, Any] = {}

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float32 = "float32"
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        device_count=lambda: 0,
    )

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    torch_mod.no_grad = _NoGrad
    torch_mod.inference_mode = _NoGrad

    class _FakeTensor:
        """Tiny stand-in for a torch tensor — supports ``shape``, indexing,
        ``.to``, and iteration enough for our handler's decode path."""

        def __init__(self, data, shape):
            self.data = data
            self.shape = tuple(shape)
            self.device = "cpu"

        def __getitem__(self, idx):
            if isinstance(idx, int):
                if len(self.shape) <= 1:
                    return self.data[idx]
                row = self.data[idx]
                return _FakeTensor(row, self.shape[1:])
            if isinstance(idx, slice):
                start = idx.start or 0
                stop = idx.stop if idx.stop is not None else len(self.data)
                step = idx.step or 1
                sliced = self.data[start:stop:step]
                return _FakeTensor(sliced, (len(sliced),))
            return self

        def __len__(self):
            return self.shape[0] if self.shape else 0

        def __iter__(self):
            return iter(self.data)

        def to(self, *args, **kwargs):
            return self

        def numpy(self):
            return self.data

    torch_mod.Tensor = _FakeTensor
    torch_mod._FakeTensor = _FakeTensor

    sys.modules["torch"] = torch_mod
    refs["torch"] = torch_mod
    refs["FakeTensor"] = _FakeTensor

    try:
        import numpy as _np
    except Exception:
        np_mod = types.ModuleType("numpy")
        sys.modules["numpy"] = np_mod

    try:
        import PIL
        from PIL import Image
    except Exception:
        raise RuntimeError("PIL is required for tests")

    qvl_mod = types.ModuleType("qwen_vl_utils")

    def _process_vision_info(messages):
        imgs: List[Any] = []
        for m in messages or []:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "image":
                        imgs.append(b.get("image"))
        return imgs, []

    qvl_mod.process_vision_info = _process_vision_info
    sys.modules["qwen_vl_utils"] = qvl_mod
    refs["qwen_vl_utils"] = qvl_mod

    transformers_mod = types.ModuleType("transformers")

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            for k, v in kwargs.items():
                setattr(self, k, v)
            refs.setdefault("bnb_history", []).append(dict(kwargs))

    transformers_mod.BitsAndBytesConfig = FakeBitsAndBytesConfig

    class FakeTokenizer:
        def __init__(self, name: str):
            self.name_or_path = name
            self.decode_calls: List[Any] = []
            self.batch_decode_calls: List[Any] = []

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            self.decode_calls.append(list(ids) if hasattr(ids, "__iter__") else ids)
            try:
                seq = list(ids)
            except Exception:
                return str(ids)
            return _ids_to_text(seq)

        def batch_decode(self, ids, skip_special_tokens: bool = True) -> List[str]:
            self.batch_decode_calls.append(ids)
            out: List[str] = []
            try:
                iterable = list(ids)
            except Exception:
                iterable = [ids]
            for row in iterable:
                try:
                    seq = list(row)
                except Exception:
                    seq = [row]
                out.append(_ids_to_text(seq))
            return out

    class FakeProcessor:
        """Returns deterministic encoded tensors (a dict) and applies a chat
        template that records what it was given."""

        def __init__(self, name: str):
            self.name_or_path = name
            self.tokenizer = FakeTokenizer(name)
            self.apply_chat_template_calls: List[Dict[str, Any]] = []
            self.processor_calls: List[Dict[str, Any]] = []

        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True, **_):
            self.apply_chat_template_calls.append(
                {
                    "messages": list(messages),
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                }
            )
            parts: List[str] = []
            for m in messages:
                c = m.get("content", "")
                if isinstance(c, list):
                    bits: List[str] = []
                    for b in c:
                        if isinstance(b, dict):
                            if b.get("type") == "text":
                                bits.append(str(b.get("text", "")))
                            elif b.get("type") == "image":
                                bits.append("<image>")
                            else:
                                bits.append(str(b))
                    c = " ".join(bits)
                parts.append("<|{r}|>\n{c}".format(r=m.get("role", "user"), c=c))
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
            return "\n".join(parts)

        def __call__(self, text=None, images=None, return_tensors=None,
                     padding=False, videos=None, **kwargs):
            self.processor_calls.append(
                {
                    "text": text,
                    "images": images,
                    "videos": videos,
                    "return_tensors": return_tensors,
                    "padding": padding,
                    "extra": dict(kwargs),
                }
            )
            text_str = text if isinstance(text, str) else (
                text[0] if isinstance(text, list) and text else ""
            )
            tokens = (text_str or "").split()
            ids = [hash(t) & 0xFFFF for t in tokens]
            input_ids = _FakeTensor([ids], (1, len(ids)))
            n_images = 0
            if isinstance(images, list):
                n_images = len(images)
            elif images is not None:
                n_images = 1
            return {
                "input_ids": input_ids,
                "attention_mask": _FakeTensor(
                    [[1] * len(ids)], (1, len(ids))
                ),
                "_n_images": n_images,
                "_prompt_text": text_str,
            }

    class FakeModel:
        """Deterministic generator. ``generate`` returns a (1, T+G) tensor of
        ids that decode back to a string containing the canonical marker plus
        a reference to the prompt's image count."""

        construction_count = 0

        def __init__(self, name: str, **kwargs):
            FakeModel.construction_count += 1
            self.name = name
            self.kwargs = dict(kwargs)
            self.device = "cpu"
            refs["last_model_kwargs"] = dict(kwargs)
            refs["last_model_name"] = name

        def to(self, *args, **kwargs):
            return self

        def _set_inference_mode(self):
            return self

        def generate(self, **kwargs):
            input_ids = kwargs.get("input_ids")
            n_images = int(kwargs.get("_n_images", 0) or 0)
            prompt_text = kwargs.get("_prompt_text", "")
            max_new_tokens = int(kwargs.get("max_new_tokens", 16))

            if "Locate the" in (prompt_text or "") and "bounding box" in (prompt_text or ""):
                response = "The bus is at [120, 50, 380, 290] in the image."
            else:
                response = f"Mock VLM answer about {n_images} image(s)"

            response_tokens = response.split()
            if len(response_tokens) > max_new_tokens:
                response_tokens = response_tokens[:max_new_tokens]

            prompt_ids: List[int] = []
            if input_ids is not None:
                try:
                    prompt_ids = list(input_ids.data[0])
                except Exception:
                    try:
                        prompt_ids = list(input_ids[0])
                    except Exception:
                        prompt_ids = []

            new_ids = [_token_to_id(t) for t in response_tokens]
            full_ids = list(prompt_ids) + new_ids
            return _FakeTensor([full_ids], (1, len(full_ids)))

    setattr(FakeModel, "eval", FakeModel._set_inference_mode)

    class _AutoProcessor:
        @staticmethod
        def from_pretrained(name: str, **kwargs):
            proc = FakeProcessor(name)
            refs["last_processor"] = proc
            return proc

    class _AutoModelForVision2Seq:
        @staticmethod
        def from_pretrained(name: str, **kwargs):
            return FakeModel(name, **kwargs)

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs):
            return FakeTokenizer(name)

    transformers_mod.AutoProcessor = _AutoProcessor
    transformers_mod.AutoModelForVision2Seq = _AutoModelForVision2Seq
    transformers_mod.AutoTokenizer = _AutoTokenizer
    sys.modules["transformers"] = transformers_mod

    refs["FakeProcessor"] = FakeProcessor
    refs["FakeModel"] = FakeModel
    refs["FakeTokenizer"] = FakeTokenizer
    refs["FakeBitsAndBytesConfig"] = FakeBitsAndBytesConfig
    refs["transformers"] = transformers_mod
    return refs




_TOKEN_DICT: Dict[int, str] = {}


def _token_to_id(tok: str) -> int:
    tid = (hash(tok) & 0xFFFF) | 0x10000
    _TOKEN_DICT[tid] = tok
    return tid


def _ids_to_text(ids: List[int]) -> str:
    parts: List[str] = []
    for i in ids:
        try:
            ii = int(i)
        except Exception:
            continue
        if ii in _TOKEN_DICT:
            parts.append(_TOKEN_DICT[ii])
    return " ".join(parts)


REFS = _install_stubs()

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler as H


def _reset_engine() -> None:
    H._MODEL_INSTANCE = None
    REFS["FakeModel"].construction_count = 0




class _BlobHandler(BaseHTTPRequestHandler):
    routes: Dict[str, Tuple[bytes, str]] = {}

    def do_GET(self):
        item = self.routes.get(self.path)
        if item is None:
            self.send_response(404)
            self.end_headers()
            return
        body, ctype = item
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args, **kwargs):
        return


def _start_blob_server(blobs: Dict[str, Tuple[bytes, str]]) -> Tuple[Any, int]:
    _BlobHandler.routes = blobs
    httpd = HTTPServer(("127.0.0.1", 0), _BlobHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def _make_solid_image(rgb=(255, 0, 0), size=(64, 64)) -> bytes:
    from PIL import Image as _Image

    img = _Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()




_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        msg = f"  FAIL  {name}: {detail}" if detail else f"  FAIL  {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")




def test_image_resolver_url_and_b64():
    _section("image resolver -- URL / b64 / data URI")
    img_bytes = _make_solid_image((123, 45, 67))
    raw_b64 = base64.b64encode(img_bytes).decode("ascii")

    out = H._resolve_image_spec(raw_b64)
    _check("raw b64 decodes to bytes", out == img_bytes, f"len={len(out)}")

    out = H._resolve_image_spec("data:image/png;base64," + raw_b64)
    _check("data URI decodes to bytes", out == img_bytes)

    out = H._resolve_image_spec({"type": "b64", "data": raw_b64})
    _check("dict type=b64 form decodes", out == img_bytes)

    httpd, port = _start_blob_server({"/img.png": (img_bytes, "image/png")})
    try:
        url = f"http://127.0.0.1:{port}/img.png"
        out = H._resolve_image_spec({"image_url": {"url": url}})
        _check("OpenAI-style image_url block fetches", out == img_bytes)
        out = H._resolve_image_spec(url)
        _check("plain http URL fetches", out == img_bytes)
        out = H._resolve_image_spec({"type": "url", "data": url})
        _check("dict type=url form fetches", out == img_bytes)
    finally:
        httpd.shutdown()


def test_message_blocks_extracted():
    _section("message blocks -- text + image content parsed")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this picture?"},
                {"type": "image_url", "image_url": {"url": "http://x/img.png"}},
            ],
        }
    ]
    norm = H._normalize_messages(messages)
    _check("one message normalized", len(norm) == 1)
    _check("role preserved", norm[0]["role"] == "user")
    _check("text block extracted", "What's in this picture?" in norm[0]["text_parts"])
    _check("image spec extracted", len(norm[0]["image_specs"]) == 1, str(norm[0]))

    norm2 = H._normalize_messages(
        [{"role": "user", "content": "Hello there"}]
    )
    _check("string content yields one text part", norm2[0]["text_parts"] == ["Hello there"])
    _check("string content has no images", norm2[0]["image_specs"] == [])

    raised = False
    try:
        H._normalize_messages("not a list")
    except ValueError:
        raised = True
    _check("non-list messages rejected", raised)

    raised = False
    try:
        H._normalize_messages([{"role": "bogus", "content": "x"}])
    except ValueError:
        raised = True
    _check("invalid role rejected", raised)


def test_chat_template_application_per_family():
    _section("chat template -- per-family adapters")
    norm = H._normalize_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image_url", "image_url": {"url": "u"}},
                ],
            }
        ]
    )
    msgs = H._build_chat_template_messages(norm, "qwen2-vl", image_count=1)
    _check("qwen2-vl produces list content", isinstance(msgs[0]["content"], list))
    types_seen = {b.get("type") for b in msgs[0]["content"] if isinstance(b, dict)}
    _check("qwen2-vl includes image + text", "image" in types_seen and "text" in types_seen)

    msgs = H._build_chat_template_messages(norm, "llava", image_count=1)
    _check("llava prefixes <image>", "<image>" in msgs[0]["content"])
    _check("llava keeps text", "hi" in msgs[0]["content"])

    msgs = H._build_chat_template_messages(norm, "phi3-vision", image_count=1)
    _check("phi3-vision uses <|image_1|>", "<|image_1|>" in msgs[0]["content"])


def test_caption_task_dispatch():
    _section("caption task dispatch")
    _reset_engine()
    img_bytes = _make_solid_image((10, 20, 30))
    httpd, port = _start_blob_server({"/c.png": (img_bytes, "image/png")})
    try:
        url = f"http://127.0.0.1:{port}/c.png"
        out = H.handler(
            {
                "input": {
                    "task": "caption",
                    "image_url": url,
                    "max_new_tokens": 32,
                }
            }
        )
        _check("no error", "error" not in out, str(out))
        _check("task echoed", out.get("task") == "caption", str(out.get("task")))
        _check("image_count == 1", out.get("image_count") == 1, str(out.get("image_count")))
        _check("response contains mock marker",
               "Mock VLM answer" in out.get("response", ""),
               out.get("response", "")[:200])

        proc = REFS["last_processor"]
        last_call = proc.apply_chat_template_calls[-1]
        joined = ""
        for m in last_call["messages"]:
            c = m.get("content")
            if isinstance(c, str):
                joined += c
            elif isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "text":
                        joined += b.get("text", "")
        _check("caption prompt synthesized",
               "Describe this image in one sentence." in joined,
               joined[:200])
    finally:
        httpd.shutdown()


def test_caption_long_task_dispatch():
    _section("caption_long task dispatch")
    _reset_engine()
    img_bytes = _make_solid_image((200, 0, 0))
    out = H.handler(
        {
            "input": {
                "task": "caption_long",
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
                "max_new_tokens": 64,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check("task is caption_long", out.get("task") == "caption_long")
    proc = REFS["last_processor"]
    last_call = proc.apply_chat_template_calls[-1]
    joined_text = ""
    for m in last_call["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "text":
                    joined_text += b.get("text", "")
        elif isinstance(c, str):
            joined_text += c
    _check("caption_long prompt mentions detail",
           "in detail" in joined_text.lower() or "3-5 sentences" in joined_text,
           joined_text[:200])


def test_vqa_task_dispatch():
    _section("vqa task dispatch")
    _reset_engine()
    img_bytes = _make_solid_image((40, 40, 200))
    out = H.handler(
        {
            "input": {
                "task": "vqa",
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
                "question": "What color is the bus?",
                "max_new_tokens": 16,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check("task is vqa", out.get("task") == "vqa")
    _check("image_count == 1", out.get("image_count") == 1)
    proc = REFS["last_processor"]
    last_call = proc.apply_chat_template_calls[-1]
    joined_text = ""
    for m in last_call["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "text":
                    joined_text += b.get("text", "")
        elif isinstance(c, str):
            joined_text += c
    _check("VQA prompt includes the question",
           "What color is the bus?" in joined_text,
           joined_text[:200])

    out_err = H.handler(
        {
            "input": {
                "task": "vqa",
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
            }
        }
    )
    _check("vqa missing question errors", "error" in out_err, str(out_err))


def test_chat_multi_turn():
    _section("chat -- multi-turn with one image")
    _reset_engine()
    img_bytes = _make_solid_image((11, 22, 33))
    out = H.handler(
        {
            "input": {
                "task": "chat",
                "messages": [
                    {"role": "system", "content": "You describe images."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What's in this image?"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(img_bytes).decode("ascii")
                                },
                            },
                        ],
                    },
                    {"role": "assistant", "content": "A blue rectangle."},
                    {"role": "user", "content": "Are you sure?"},
                ],
                "max_new_tokens": 16,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check("response present", isinstance(out.get("response"), str))
    _check("image_count == 1", out.get("image_count") == 1)
    proc = REFS["last_processor"]
    last_call = proc.apply_chat_template_calls[-1]
    roles = [m.get("role") for m in last_call["messages"]]
    _check("all four roles forwarded",
           roles == ["system", "user", "assistant", "user"], str(roles))


def test_chat_two_images():
    _section("chat -- single turn with two images")
    _reset_engine()
    a = _make_solid_image((255, 0, 0))
    b = _make_solid_image((0, 255, 0))
    out = H.handler(
        {
            "input": {
                "task": "chat",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Compare these."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(a).decode("ascii")
                                },
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(b).decode("ascii")
                                },
                            },
                        ],
                    }
                ],
                "max_new_tokens": 16,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check("image_count == 2", out.get("image_count") == 2, str(out.get("image_count")))
    _check("response mentions 2", "2 image" in out.get("response", ""), out.get("response", "")[:200])


def test_grounding_bbox_parser():
    _section("grounding bbox parser -- multiple formats")

    bbox = H.parse_bbox("The bus is at [120, 50, 380, 290]")
    _check("bracket form parses", bbox == [120.0, 50.0, 380.0, 290.0], str(bbox))

    bbox = H.parse_bbox('Found: {"bbox": [10.5, 20.0, 50.5, 80.0]}')
    _check("json-key form parses", bbox == [10.5, 20.0, 50.5, 80.0], str(bbox))

    bbox = H.parse_bbox("<|box_start|>(15,25),(65,95)<|box_end|>")
    _check("qwen tuple form parses", bbox == [15.0, 25.0, 65.0, 95.0], str(bbox))

    bbox = H.parse_bbox("Coordinates: 100, 200, 300, 400 inside image")
    _check("comma form parses", bbox == [100.0, 200.0, 300.0, 400.0], str(bbox))

    bbox = H.parse_bbox("[300, 400, 100, 200]")
    _check("reordered bbox normalized",
           bbox == [100.0, 200.0, 300.0, 400.0], str(bbox))

    bbox = H.parse_bbox("Sorry, I cannot find it.")
    _check("no bbox returns None", bbox is None, str(bbox))


def test_grounding_task_end_to_end():
    _section("grounding task -- end-to-end with bbox in response")
    _reset_engine()
    img_bytes = _make_solid_image((1, 2, 3))
    out = H.handler(
        {
            "input": {
                "task": "grounding",
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
                "target": "bus",
                "max_new_tokens": 32,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:400])
    _check("task is grounding", out.get("task") == "grounding")
    _check("bbox key present", "bbox" in out, str(out.keys()))
    _check("bbox parsed correctly",
           out.get("bbox") == [120.0, 50.0, 380.0, 290.0],
           str(out.get("bbox")))
    _check("supports_grounding flag present",
           "supports_grounding" in out, str(out.keys()))

    out_err = H.handler(
        {
            "input": {
                "task": "grounding",
                "image_b64": base64.b64encode(img_bytes).decode("ascii"),
            }
        }
    )
    _check("grounding missing target errors", "error" in out_err, str(out_err))


def test_batch_requests():
    _section("batch requests -- multiple in one call")
    _reset_engine()
    img = _make_solid_image((99, 99, 99))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "requests": [
                    {"task": "caption", "image_b64": b64, "max_new_tokens": 8},
                    {
                        "task": "vqa",
                        "image_b64": b64,
                        "question": "Color?",
                        "max_new_tokens": 8,
                    },
                    {
                        "task": "chat",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64," + b64
                                        },
                                    },
                                ],
                            }
                        ],
                        "max_new_tokens": 8,
                    },
                ]
            }
        }
    )
    _check("no top-level error", "error" not in out, str(out)[:400])
    _check("count == 3", out.get("count") == 3, str(out.get("count")))
    results = out.get("results") or []
    _check("3 results", len(results) == 3)
    tasks = [r.get("task") for r in results]
    _check("tasks preserved per-request", tasks == ["caption", "vqa", "chat"], str(tasks))
    for r in results:
        _check(f"{r.get('task')} got response",
               isinstance(r.get("response"), str) and r.get("response"),
               str(r)[:200])


def test_per_request_error_capture():
    _section("per-request error capture")
    _reset_engine()
    img = _make_solid_image((1, 1, 1))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "requests": [
                    {"task": "caption", "image_b64": b64, "max_new_tokens": 4},
                    {"task": "vqa", "question": "What?"},
                    {"task": "caption", "image_b64": b64, "max_new_tokens": 4},
                ]
            }
        }
    )
    _check("batch returns 3 results", len(out.get("results", [])) == 3)
    results = out["results"]
    _check("first result ok", "error" not in results[0], str(results[0])[:200])
    _check("second result has error", "error" in results[1], str(results[1]))
    _check("third result ok", "error" not in results[2], str(results[2])[:200])


def test_custom_max_new_tokens():
    _section("custom max_new_tokens honored")
    _reset_engine()
    img = _make_solid_image((100, 100, 100))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "task": "caption",
                "image_b64": b64,
                "max_new_tokens": 2,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:200])
    words = out.get("response", "").split()
    _check("response truncated to <=2 words",
           len(words) <= 2, f"got {len(words)} words: {words}")
    _check("finish_reason is length when truncated",
           out.get("finish_reason") == "length", str(out.get("finish_reason")))


def test_quantize_4bit_passed_to_loader():
    _section("4-bit quantization config built and passed to loader")
    _reset_engine()
    img = _make_solid_image((50, 50, 50))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "task": "caption",
                "image_b64": b64,
                "max_new_tokens": 4,
                "quantize": "4bit",
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    kwargs = REFS.get("last_model_kwargs") or {}
    _check("quantization_config forwarded to model loader",
           "quantization_config" in kwargs,
           str(list(kwargs.keys())))
    cfg = kwargs.get("quantization_config")
    _check("config is 4-bit",
           cfg is not None and getattr(cfg, "load_in_4bit", False) is True,
           str(getattr(cfg, "kwargs", cfg)))


def test_model_swap_rejected():
    _section("model swap at runtime rejected with helpful error")
    _reset_engine()
    img = _make_solid_image((7, 7, 7))
    b64 = base64.b64encode(img).decode("ascii")
    out1 = H.handler(
        {
            "input": {
                "task": "caption",
                "image_b64": b64,
                "max_new_tokens": 4,
            }
        }
    )
    _check("first call ok", "error" not in out1, str(out1)[:200])
    loaded_name = REFS.get("last_model_name")
    _check("default model loaded",
           loaded_name == "Qwen/Qwen2-VL-2B-Instruct",
           str(loaded_name))

    out2 = H.handler(
        {
            "input": {
                "task": "caption",
                "image_b64": b64,
                "max_new_tokens": 4,
                "model": "llava-hf/llava-1.5-7b-hf",
            }
        }
    )
    _check("swap is rejected", "error" in out2, str(out2)[:300])
    _check("error mentions binding",
           "bound to model" in (out2.get("error") or ""),
           str(out2.get("error")))


def test_unknown_model_rejected():
    _section("unknown model not in allow-list is rejected")
    _reset_engine()
    img = _make_solid_image((1, 2, 3))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "task": "caption",
                "image_b64": b64,
                "max_new_tokens": 4,
                "model": "fake/not-a-real-model",
            }
        }
    )
    _check("unknown model errors", "error" in out, str(out)[:200])
    _check("error mentions allow-list",
           "not in the curated allow-list" in (out.get("error") or ""),
           str(out.get("error")))


def test_unknown_task_rejected():
    _section("unknown task rejected")
    _reset_engine()
    img = _make_solid_image((1, 1, 1))
    b64 = base64.b64encode(img).decode("ascii")
    out = H.handler(
        {
            "input": {
                "task": "totally_made_up",
                "image_b64": b64,
            }
        }
    )
    _check("unknown task errors", "error" in out, str(out)[:200])


def test_chat_with_url_image_via_local_server():
    _section("chat with URL image (via local HTTP server)")
    _reset_engine()
    img_bytes = _make_solid_image((44, 55, 66))
    httpd, port = _start_blob_server({"/x.png": (img_bytes, "image/png")})
    try:
        url = f"http://127.0.0.1:{port}/x.png"
        out = H.handler(
            {
                "input": {
                    "task": "chat",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe please"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": url},
                                },
                            ],
                        }
                    ],
                    "max_new_tokens": 8,
                }
            }
        )
        _check("no error", "error" not in out, str(out)[:300])
        _check("image fetched and counted", out.get("image_count") == 1, str(out))
    finally:
        httpd.shutdown()




def main() -> int:
    suites = [
        test_image_resolver_url_and_b64,
        test_message_blocks_extracted,
        test_chat_template_application_per_family,
        test_caption_task_dispatch,
        test_caption_long_task_dispatch,
        test_vqa_task_dispatch,
        test_chat_multi_turn,
        test_chat_two_images,
        test_grounding_bbox_parser,
        test_grounding_task_end_to_end,
        test_batch_requests,
        test_per_request_error_capture,
        test_custom_max_new_tokens,
        test_quantize_4bit_passed_to_loader,
        test_model_swap_rejected,
        test_unknown_model_rejected,
        test_unknown_task_rejected,
        test_chat_with_url_image_via_local_server,
    ]
    for fn in suites:
        try:
            fn()
        except Exception:
            print(f"  ERROR  {fn.__name__} raised:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)

    print(f"\n--- {len(_FAILURES)} failure(s) ---")
    if _FAILURES:
        for f in _FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
