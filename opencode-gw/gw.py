"""Gateway OpenCode Console (opencode.ai/inference) per litellm.

Perche' esiste (verificato 2026-12-09 dal container litellm):
1. litellm interroga SEMPRE il listing su {scheme}://{host}/v1/models
   (litellm/llms/openai/chat/gpt_transformation.py:_fetch_model_ids ignora
   il path dell'api_base). Su opencode.ai/v1/models il sito risponde 404
   HTML -> JSONDecodeError. Il catalogo vive su
   /inference/openai/v1/models (e /inference/v1/models, stesso contenuto).
2. Gli id pubblici devono essere "opencode/<id-nativo>" (pattern
   groq/gemini/cloudflare): la capture della wildcard opencode/* toglie il
   prefisso e a OpenCode arriva l'id nativo.
3. Il listing NON e' nella forma che litellm/reasoning_clamp leggono:
   - contesto in limit.context (non context_length): senza traduzione il
     clamp dimensiona su DEFAULT_CONTEXT e manda 400 sui modelli piccoli;
   - reasoning in capabilities.reasoning.effort (non
     reasoning_parameters.efforts): senza traduzione il vocabolario non e'
     validabile;
   - media in modalities.input come MIME (image/png, application/pdf,
     audio/*, video/*): _DYN_MEDIA di reasoning_clamp confronta token nudi
     ("image", "file", "audio", "video"), quindi qui si traducono nei flag
     supports_vision/supports_pdf_input/supports_audio_input/
     supports_video_input;
   - il catalogo contiene anche modelli NON chat (image, video, embedding,
     decision, realtime, transcription): la wildcard e' mode chat, quindi
     con CHAT_ONLY=1 (default) restano fuori (2026-12-09: 85 chat su 116).

Path: l'api_base in config e' http://opencode-gw/inference/openai/v1, cosi'
le chiamate chat (che litellm costruisce come api_base + /chat/completions)
passano INALTERATE. Solo il listing viene riscritto:
  /v1/models (litellm)                      -> /inference/openai/v1/models
  /inference/openai/v1/models (rclamp)      -> invariato
Nessun altro rewrite: meno superficie di errore che riscrivere /v1/*.

Auth: di default il gateway INOLTRA l'Authorization del client (la key di
config.yaml). Su /models però la key viene TOLTA con MODELS_PUBLIC=1
(default): il catalogo pubblico e quello keyed sono identici (verificato
2026-12-09: 116 id, nessuna differenza) e la key non deve poter rompere il
listing (dal host la stessa key rispondeva 403 "Workspace access denied").
Con MODELS_PUBLIC=0 il listing usa la key del client (workspace-aware).

CACHE LISTING (MODELS_CACHE=1, default): l'ultima lista valida (gia'
prefixed/tradotta) e' salvata su disco e servita quando l'upstream fallisce
(header X-Models-Cache: stale), cosi' litellm non mostra ZERO modelli
opencode/* durante un outage.

Config via env:
  UPSTREAM        - base URL upstream (default https://opencode.ai)
  ID_PREFIX       - prefisso degli id pubblici (default "opencode/")
  PORT            - porta di ascolto (default 80)
  GW_PROXY        - proxy HTTPS per l'upstream (llmtrim)
  GW_CA           - bundle CA (usato solo se il file esiste)
  CHAT_ONLY       - "1" (default) = solo type=="chat" nel listing
  MODELS_PUBLIC   - "1" (default) = niente Authorization sul listing
  MODELS_CACHE    - "1" (default) = cache last-good del listing
  MODELS_CACHE_FILE - path del file cache (default /cache/models.json)
"""
import json
import os
import time

import httpx
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("UPSTREAM", "https://opencode.ai").rstrip("/")
ID_PREFIX = os.environ.get("ID_PREFIX", "opencode/")
PORT = int(os.environ.get("PORT", "80"))
PROXY = os.environ.get("GW_PROXY")
CA = os.environ.get("GW_CA", "/data/ca-bundle.pem")
CHAT_ONLY = os.environ.get("CHAT_ONLY", "1") == "1"
MODELS_PUBLIC = os.environ.get("MODELS_PUBLIC", "1") == "1"
MODELS_CACHE = os.environ.get("MODELS_CACHE", "1") == "1"
CACHE_FILE = os.environ.get("MODELS_CACHE_FILE", "/cache/models.json")

# path upstream del listing. Due route lo raggiungono: litellm (/v1/models,
# host-only) e reasoning_clamp (_fetch_pattern_models, {api_base}/models).
MODELS_UPSTREAM_PATH = "/inference/openai/v1/models"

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
AUTH_HEADERS = {"authorization", "x-api-key"}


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


def _media_flags(mods):
    """modalities.input (MIME) -> flag booleani letti da reasoning_clamp.

    _MEDIA_MODALITIES confronta token nudi ("image", "pdf", "audio",
    "video"); il listing OpenCode usa MIME ("image/png",
    "application/pdf", ...). modalities.input e' ESAUSTIVO: qui si emettono
    anche i False, cosi' _DYN_MEDIA sa che un modello text-only NON legge
    immagini (senza flag resterebbe IGNOTO, e un media testuale verrebbe
    instradato su un modello che risponde 400).
    """
    if not isinstance(mods, (list, tuple)) or not mods:
        return {}
    norm = {str(x).strip().lower() for x in mods}
    return {
        "supports_vision": any(x.startswith("image/") for x in norm),
        "supports_pdf_input": "application/pdf" in norm,
        "supports_audio_input": any(x.startswith("audio/") for x in norm),
        "supports_video_input": any(x.startswith("video/") for x in norm),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("gw: " + fmt % args, flush=True)

    def _upstream_headers(self, models=False):
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP_HEADERS}
        if models and MODELS_PUBLIC:
            # catalogo pubblico == catalogo keyed (verificato 2026-12-09):
            # il listing non deve dipendere dallo stato del workspace
            headers = {k: v for k, v in headers.items()
                       if k.lower() not in AUTH_HEADERS}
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

        - filtro type=="chat" (CHAT_ONLY): la wildcard e' mode chat, gli
          altri tipi non sarebbero chiamabili (400 a runtime);
        - id con ID_PREFIX (capture della wildcard lo rimuove);
        - context_length <- limit.context (contesto REALE per-modello,
          _DYN_CTX) e max_output_tokens <- limit.output;
        - reasoning_parameters.efforts <- capabilities.reasoning.effort;
        - flag supporti media da modalities.input (_DYN_MEDIA).
        """
        try:
            j = json.loads(data)
            out = []
            for m in j.get("data", []):
                if not isinstance(m, dict) or "id" not in m:
                    continue
                if CHAT_ONLY and str(m.get("type") or "chat") != "chat":
                    continue
                mid = str(m["id"])
                if not mid.startswith(ID_PREFIX):
                    m["id"] = ID_PREFIX + mid
                lim = m.get("limit") if isinstance(m.get("limit"), dict) else {}
                ctx = lim.get("context")
                if isinstance(ctx, (int, float)) and ctx > 0:
                    m["context_length"] = int(ctx)
                out_len = lim.get("output")
                if isinstance(out_len, (int, float)) and out_len > 0:
                    m["max_output_tokens"] = int(out_len)
                caps = m.get("capabilities") if isinstance(m.get("capabilities"), dict) else {}
                reasoning = caps.get("reasoning") if isinstance(caps.get("reasoning"), dict) else {}
                raw_eff = reasoning.get("effort")
                if isinstance(raw_eff, (list, tuple)):
                    efforts = [str(x).strip().lower() for x in raw_eff
                               if isinstance(x, str) and str(x).strip()]
                    if efforts:
                        m["reasoning_parameters"] = {"efforts": efforts}
                if reasoning.get("supported"):
                    m.setdefault("reasoning_parameters", {})["supported"] = True
                mods = (m.get("modalities") or {}).get("input") \
                    if isinstance(m.get("modalities"), dict) else None
                m.update(_media_flags(mods))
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
        headers = self._upstream_headers(models=models)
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
                msg = json.dumps({"error": {"message": "opencode-gw: models upstream unavailable"}}).encode()
                self._send(502, {"Content-Type": "application/json"}, msg)
                return
            # passthrough con streaming (SSE compreso): body delimitato da close
            with client.stream(method, target, content=body, headers=headers) as r:
                self.send_response(r.status_code)
                for k, v in r.headers.items():
                    if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in r.iter_raw():
                    if chunk:
                        self.wfile.write(chunk)
        except Exception as e:
            msg = json.dumps({"error": {"message": f"opencode-gw: {type(e).__name__}: {e}"}}).encode()
            self._send(502, {"Content-Type": "application/json"}, msg)


ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
