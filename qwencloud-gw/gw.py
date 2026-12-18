"""Gateway QwenCloud Token Plan (token-plan.maas.qwencloudapi.com) per litellm.

Perche' esiste (verificato 2026-12-17 dal container litellm):
1. litellm interroga SEMPRE il listing su {scheme}://{host}/v1/models
   (litellm/llms/openai/chat/gpt_transformation.py:_fetch_model_ids ignora
   il path dell'api_base). Su token-plan.maas.qwencloudapi.com/v1/models
   risponde 404; il catalogo vive su /compatible-mode/v1/models.
2. Gli id pubblici devono essere "qwencloud/<id-nativo>": la capture della
   wildcard qwencloud/* toglie il prefisso e a QwenCloud arriva l'id nativo.
3. Il listing NON nella forma attesa da litellm/reasoning_clamp:
   - espone SOLO id/created/object/owned_by (niente context_length,
     modalita' o reasoning_parameters): il gateway inietta i metadati
     statici per-modello dai doc QwenCloud (context_length,
     max_output_tokens, supports_vision/video, reasoning_parameters.efforts);
   - contiene anche modelli NON chat (image, video, audio, decision):
     la wildcard e' mode chat, quindi con FILTER=1 (default) restano fuori.
4. Il listing richiede l'API key (401 senza): l'Authorization del client
   viene INOLTRATO anche su /models.

Path: l'api_base in config e' http://qwencloud-gw/compatible-mode/v1, cosi'
le chiamate chat (api_base + /chat/completions) passano INALTERATE. Solo il
listing viene riscritto:
  /v1/models (litellm)                          -> /compatible-mode/v1/models
  /compatible-mode/v1/models (rclamp)           -> invariato
Nessun altro rewrite.

CACHE LISTING (MODELS_CACHE=1, default): l'ultima lista valida (gia'
prefixed/integrata coi metadati) e' salvata su disco e servita quando
l'upstream fallisce (header X-Models-Cache: stale), cosi' litellm non mostra
ZERO modelli qwencloud/* durante un outage.

Config via env:
  UPSTREAM          - base URL upstream (default
                      https://token-plan.maas.qwencloudapi.com)
  ID_PREFIX         - prefisso degli id pubblici (default "qwencloud/")
  PORT              - porta di ascolto (default 80)
  GW_PROXY          - proxy HTTPS per l'upstream
  GW_CA             - bundle CA (usato solo se il file esiste)
  FILTER            - "1" (default) = esclude i modelli non-chat
  MODELS_CACHE      - "1" (default) = cache last-good del listing
  MODELS_CACHE_FILE - path del file cache (default /cache/models.json)
"""
import base64
import io
import json
import os
import re
import time

import httpx
from PIL import Image
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get(
    "UPSTREAM", "https://token-plan.maas.qwencloudapi.com").rstrip("/")
ID_PREFIX = os.environ.get("ID_PREFIX", "qwencloud/")
PORT = int(os.environ.get("PORT", "80"))
PROXY = os.environ.get("GW_PROXY")
CA = os.environ.get("GW_CA", "/data/ca-bundle.pem")
FILTER = os.environ.get("FILTER", "1") == "1"
MODELS_CACHE = os.environ.get("MODELS_CACHE", "1") == "1"
CACHE_FILE = os.environ.get("MODELS_CACHE_FILE", "/cache/models.json")

# Immagini inline (data URL) nelle chat: QwenCloud risponde 400 "Download
# multimodal file timed out" quando l'immagine base64 supera ~1 MB (verificato
# 2026-12-17: 2,17 MB -> timeout, 633 KB -> ok). Le screenshot dei tool
# (1080x1920) vengono quindi ricodificate in JPEG piu' piccole prima dell'invio.
IMAGE_MAX_B64 = int(os.environ.get("IMAGE_MAX_B64", "150000"))
IMAGE_MAX_SIDE = int(os.environ.get("IMAGE_MAX_SIDE", "1024"))
IMAGE_JPEG_QUALITY = int(os.environ.get("IMAGE_JPEG_QUALITY", "70"))

_DATA_IMAGE_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)

# path upstream del listing. Due route lo raggiungono: litellm (/v1/models,
# host-only) e reasoning_clamp (_fetch_pattern_models, {api_base}/models).
MODELS_UPSTREAM_PATH = "/compatible-mode/v1/models"

# Modelli NON chat del catalogo Token Plan: media (image/video/audio) e
# decision model, non instradabili da una wildcard mode chat.
_EXCLUDE_RE = re.compile(
    r"(?:^|[-_.])(?:image|video|audio|tts|asr|realtime)(?:[-_.]|$)"
    r"|^(?:wan|happywan|happyhorse)",
    re.I)
_EXCLUDE_IDS = {"decision-model"}


def _drop_model(mid):
    if mid in _EXCLUDE_IDS:
        return True
    if not FILTER:
        return False
    return bool(_EXCLUDE_RE.search(mid))


# Metadati per-modello dai doc QwenCloud (docs.qwencloud.com/models/<id> e
# api-reference/chat/openai-chat), verificati il 2026-12-17. Il listing
# upstream non li espone: iniettarli qui da' a litellm/reasoning_clamp il
# contesto REALE (_DYN_CTX), le capacita' media (_DYN_MEDIA) e il
# vocabolario autorevole di reasoning_effort (_DYN_EFFORTS).
# - context_length: Context Window (prompt + output)
# - max_output_tokens: Maximum Output
# - efforts: valori VALIDI di reasoning_effort (mapping documentati:
#   es. qwen3.8 low/medium/xhigh; deepseek-v4-pro high/max; glm-5.4
#   low/high/max). Un valore non supportato upstream e' invalid_parameter_error.
_MODEL_META = {
    "qwen3.7-max": {
        "context_length": 1000000, "max_output_tokens": 131072,
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "qwen3.7-plus": {
        "context_length": 1000000, "max_output_tokens": 131072,
        "supports_vision": True, "supports_video_input": True,
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "qwen3.6-flash": {
        "context_length": 1000000, "max_output_tokens": 65536,
        "supports_vision": True, "supports_video_input": True,
        "efforts": ("low", "medium", "xhigh"),
    },
    "glm-5.2": {
        "context_length": 1048576, "max_output_tokens": 131072,
        "efforts": ("high", "max"),
    },
    "glm-5.3": {
        "context_length": 1048576, "max_output_tokens": 131072,
        "efforts": ("low", "high", "max"),
    },
    "glm-5.4": {
        "context_length": 1048576, "max_output_tokens": 131072,
        "supports_vision": True,
        "efforts": ("low", "high", "max"),
    },
    "deepseek-v4-pro": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "efforts": ("high", "max"),
    },
    "deepseek-v4-pro-0813": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "efforts": ("low", "high", "max"),
    },
    "deepseek-v4-flash-0731": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "efforts": ("low", "high", "max"),
    },
    "deepseek-v4.1-flash": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "supports_vision": True,
        "efforts": ("low", "high", "max"),
    },
    "deepseek-v4.1-flash-1017": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "supports_vision": True,
        "efforts": ("high", "max"),
    },
    "deepseek-v4.1-flash-1214": {
        "context_length": 1000000, "max_output_tokens": 393216,
        "supports_vision": True,
        "efforts": ("high", "max"),
    },
    "qwen3.8-max": {
        "context_length": 1000000, "max_output_tokens": 131072,
        "supports_vision": True, "supports_video_input": True,
        "efforts": ("low", "medium", "xhigh"),
    },
    "qwen3.8-flash": {
        "context_length": 1000000, "max_output_tokens": 131072,
        "supports_vision": True, "supports_video_input": True,
        "efforts": ("low", "medium", "xhigh"),
    },
    "qwen4-max": {
        "context_length": 1000000, "max_output_tokens": 262144,
        "supports_vision": True, "supports_video_input": True,
        "efforts": ("low", "high", "xhigh"),
    },
    "auto": {
        "context_length": 1000000, "max_output_tokens": 131072,
        "efforts": ("low", "medium", "high", "xhigh"),
    },
}

_client_kwargs = {"timeout": httpx.Timeout(600.0, connect=15.0)}
if PROXY:
    _client_kwargs["proxy"] = PROXY
# GW_CA SOLO se il file esiste davvero: httpx.Client(verify=<path>) solleva
# se il file manca (incidente 2026-11-14 con la CA di llmtrim).
if CA and os.path.exists(CA):
    _client_kwargs["verify"] = CA
client = httpx.Client(**_client_kwargs)

HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection",
               "accept-encoding", "keep-alive"}


def _load_cache():
    try:
        with open(CACHE_FILE) as f:
            j = json.load(f)
        return json.dumps(j).encode()
    except Exception:
        return None


def _save_cache(data: bytes):
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        with open(CACHE_FILE, "w") as f:
            f.write(data.decode())
    except Exception as e:
        print(f"gw: cache save skip: {e}", flush=True)


def _shrink_data_image(url: str):
    """Ricodifica un data URL immagine troppo grande; ritorna (url, changed)."""
    m = _DATA_IMAGE_RE.match(url) if isinstance(url, str) else None
    if not m or len(m.group(2)) <= IMAGE_MAX_B64:
        return url, False
    try:
        raw = base64.b64decode(m.group(2), validate=False)
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > IMAGE_MAX_SIDE:
            scale = IMAGE_MAX_SIDE / max(w, h)
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        data = b""
        for quality in (IMAGE_JPEG_QUALITY, 75, 68, 60, 52):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            if len(base64.b64encode(data)) <= IMAGE_MAX_B64:
                break
        if not data:
            return url, False
        out_b64 = base64.b64encode(data).decode("ascii")
        print(f"gw: image resize {len(m.group(2))} -> {len(out_b64)} b64 "
              f"({w}x{h} -> {im.size[0]}x{im.size[1]})", flush=True)
        return f"data:image/jpeg;base64,{out_b64}", True
    except Exception as e:
        print(f"gw: image resize skip: {type(e).__name__}: {e}", flush=True)
        return url, False


def _shrink_chat_images(body):
    """Ridimensiona i data URL immagine dentro i messaggi di una chat completion."""
    changed = False

    def walk(node):
        nonlocal changed
        if isinstance(node, dict):
            if "image_url" in node:
                val = node["image_url"]
                if isinstance(val, str):
                    new, ch = _shrink_data_image(val)
                    if ch:
                        node["image_url"] = new
                        changed = True
                elif isinstance(val, dict) and isinstance(val.get("url"), str):
                    new, ch = _shrink_data_image(val["url"])
                    if ch:
                        val = dict(val)
                        val["url"] = new
                        node["image_url"] = val
                        changed = True
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(body)
    return changed


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("gw: " + fmt % args, flush=True)

    def _upstream_headers(self, models=False):
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP_HEADERS}
        headers["Accept-Encoding"] = "identity"
        headers["Connection"] = "close"
        return headers

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def do_DELETE(self):
        self._forward("DELETE")

    def do_PUT(self):
        self._forward("PUT")

    def do_PATCH(self):
        self._forward("PATCH")

    def _send(self, status, headers, data):
        self.send_response(status)
        for k, v in headers.items():
            if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _rewrite_models(self, data: bytes) -> bytes:
        """Listing -> forma attesa da litellm/reasoning_clamp.

        - filtro dei modelli non-chat (FILTER): la wildcard e' mode chat;
        - id con ID_PREFIX (capture della wildcard lo rimuove);
        - metadati statici per-modello (_MODEL_META): context_length,
          max_output_tokens, supports_vision/supports_video_input,
          reasoning_parameters.efforts.
        """
        try:
            j = json.loads(data)
            out = []
            for m in j.get("data", []):
                if not isinstance(m, dict) or "id" not in m:
                    continue
                native = str(m["id"])
                if _drop_model(native):
                    continue
                if not native.startswith(ID_PREFIX):
                    m["id"] = ID_PREFIX + native
                meta = _MODEL_META.get(native) or {}
                ctx = meta.get("context_length")
                if isinstance(ctx, (int, float)) and ctx > 0:
                    m["context_length"] = int(ctx)
                out_len = meta.get("max_output_tokens")
                if isinstance(out_len, (int, float)) and out_len > 0:
                    m["max_output_tokens"] = int(out_len)
                for flag in ("supports_vision", "supports_pdf_input",
                             "supports_audio_input", "supports_video_input"):
                    if flag in meta:
                        m[flag] = bool(meta[flag])
                effs = meta.get("efforts")
                if isinstance(effs, (list, tuple)) and effs:
                    m["reasoning_parameters"] = {"efforts": list(effs)}
                out.append(m)
            j["data"] = out
            return json.dumps(j).encode()
        except Exception as e:
            print(f"gw: models rewrite skip: {e}", flush=True)
            return data

    def _serve_cached_models(self):
        cached = _load_cache()
        if cached is not None:
            print("gw: models upstream FAILED -> serving last-good cache", flush=True)
            self._send(200, {"Content-Type": "application/json",
                             "X-Models-Cache": "stale"}, cached)
            return True
        return False

    def _is_models(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        return path == "/v1/models" or path.endswith("/models")

    def _forward(self, method):
        models = self._is_models()
        target = UPSTREAM + (MODELS_UPSTREAM_PATH if models else self.path)
        body = None
        clen = int(self.headers.get("Content-Length") or 0)
        if clen:
            body = self.rfile.read(clen)
        if (method == "POST" and body and not models
                and self.path.split("?", 1)[0].endswith("/chat/completions")):
            try:
                payload = json.loads(body)
                if _shrink_chat_images(payload):
                    body = json.dumps(payload).encode()
            except Exception as e:
                print(f"gw: chat body rewrite skip: {type(e).__name__}: {e}", flush=True)
        headers = self._upstream_headers(models=models)
        if body is not None:
            headers = {k: v for k, v in headers.items() if k.lower() != "content-length"}
        try:
            if models:
                try:
                    with client.stream(method, target, content=body, headers=headers) as r:
                        r.read()
                        status, raw = r.status_code, r.content
                except Exception as e:
                    print(f"gw: models upstream error: {type(e).__name__}: {e}", flush=True)
                    status, raw = None, None
                if status == 200 and raw:
                    data = self._rewrite_models(raw)
                    if MODELS_CACHE:
                        _save_cache(data)
                    self._send(200, {"Content-Type": "application/json"}, data)
                    return
                if MODELS_CACHE and self._serve_cached_models():
                    return
                if status is not None:
                    self._send(status, {"Content-Type": "application/json"}, raw or b"{}")
                    return
                msg = json.dumps({"error": {"message": "qwencloud-gw: models upstream unavailable"}}).encode()
                self._send(502, {"Content-Type": "application/json"}, msg)
                return
            # passthrough con streaming (SSE compreso): body delimitato da close.
            # QwenCloud risponde a volte 400 "Download multimodal file timed out"
            # (errore transitorio dell'ingestione media, anche con immagini
            # piccole): si ritenta la stessa richiesta prima di propagare l'errore.
            retry_tokens = b"Download multimodal file timed out"
            for attempt in range(1, 4):
                try:
                    with client.stream(method, target, content=body, headers=headers) as r:
                        if r.status_code == 400:
                            r.read()
                            raw = r.content
                            if attempt < 3 and retry_tokens in raw:
                                print(f"gw: retry {attempt}/3 dopo timeout multimodale upstream", flush=True)
                                time.sleep(1.5)
                                continue
                            self._send(r.status_code, r.headers, raw)
                            return
                        self.send_response(r.status_code)
                        for k, v in r.headers.items():
                            if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                                self.send_header(k, v)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in r.iter_raw():
                            if chunk:
                                self.wfile.write(chunk)
                        return
                except Exception as e:
                    if attempt < 3:
                        print(f"gw: retry {attempt}/3 dopo errore upstream: {type(e).__name__}: {e}", flush=True)
                        time.sleep(1.5)
                        continue
                    raise
        except Exception as e:
            msg = json.dumps({"error": {"message": f"qwencloud-gw: {type(e).__name__}: {e}"}}).encode()
            self._send(502, {"Content-Type": "application/json"}, msg)


ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
