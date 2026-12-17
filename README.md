# litellm-custom

A personal LLM router built on **LiteLLM Proxy** with lightweight Python
gateways: a single OpenAI-compatible endpoint (`:4000`) that aggregates local
models (llama-swap on a dedicated PC, plus an always-on cheap stack on an
Orange Pi: llama-swap + `llm-router`), cloud providers
(synthetic.new, OpenRouter, Groq, Gemini, Ollama Cloud, Cloudflare Workers AI,
QwenCloud Token Plan), with **dynamic**
wildcard model listing, fallback policy and `reasoning_effort` handling.

```
                     ┌────────────────────────── host (blast) ──────────────────────────┐
 client (AiderDesk   │                                                                  │
 / curl / any        │   ┌──────────────────────────────┐                               │
 OpenAI SDK) ────────┼──►│  litellm  :4000              │──────────────► internet       │
 localhost:4000      │   │  + headroom callback         │   diretto     (api.groq.com,   │
                     │   │    (compressione in-process) │               openrouter.ai,     │
                     │   └──┬───┬───┬───────────────────┘               generativelanguage,│
                     │      │   │   │                                   api.synthetic.new,│
                     │      │   │   │                                   token-plan…,     │
                     │      │   │   ├────────────► llama-gate ──► blastpc:11435          │
                     │      │   │   │      (TCP gate, http|https auto, PC off → 503)      │
                     │      │   │   └────────────► llama-gate-cheap ──► 192.168.1.142    │
                     │      │   │        (TCP gate, plain HTTP, :10000 llm-router →      │
                     │      │   │         :10001 llama-swap, host down → 503)              │
                     │      │   │                                                      │
                     │      │   ├────► openrouter-gw ─┐                               │
                     │      │   ├────► groq-gw ───────┤ (diretto: nessun proxy)        │
                     │      │   ├────► gemini-gw ─────┤                               │
                     │      │   ├────► qwencloud-gw ──┤                               │
                     │      │   └────► cloudflare-gw ─┴──► internet (api.*)             │
                     │      │                                                          │
                     └────────────────────────────────────────────────────────────────┘
```

`llmtrim` (MITM proxy su :43117) e' stato **disattivato** il 2026-11-14: non
esiste piu' un hop proxy tra litellm e i provider (`HTTPS_PROXY`/`SSL_CERT_FILE`
e i `GW_PROXY` dei gateway sono stati rimossi — con il proxy spento ogni
chiamata cloud falliva con `OpenAIError: Connection error`). La compressione
del contesto ora la fa **headroom** dentro litellm (vedi sotto).
```

## Components

| Service | File | Role |
|---|---|---|
| `litellm` | `config/config.yaml` | LiteLLM proxy/router (port 4000) |
| `llama-gate` | `llama-gate/gate.py` | TCP gate to llama-swap — `GATE_TLS=auto`: tries TLS, falls back to plain HTTP on `WRONG_VERSION_NUMBER` (llama-swap runs **plain HTTP** since 2026-10-02, previously `https` self-signed with gate-side TLS termination; litellm always stays plain HTTP; PC off → 503 in ~2s) |
| `llama-gate-cheap` | `llama-gate/gate.py` (same, env-driven) | TCP gate to the **cheap stack** on the Orange Pi Zero 3W (`192.168.1.142:10000`, `llm-router`) — `GATE_TLS=0` (stdlib `http.server`, plain HTTP, the TLS probe is skipped), `GATE_LABEL` so the 503 names the right host; host down → 503 in ~2s. Why `:10000` and not `:10001`: `llm-router` answers `/v1/models` with llama-swap's **whole** list plus the synthetic `auto`, and it is the only endpoint serving the orchestrator. Since 2026-11-30 litellm exposes **only** the synthetic `auto` from the Pi (`cheap/auto`, an explicit `model_name` — the old `cheap/*` wildcard is gone, so the native ids `chat`/`deep`/`extract`/`rag`/`tool`/`vision` and the `router`/`bolt` aliases are no longer public names), while the same listing still feeds the per-model real context (`_DYN_CTX`) |
| `openrouter-gw` | `openrouter-gw/gw.py` | OpenRouter listing: path `/v1/*`→`/api/v1/*` + id prefix `openrouter/` |
| `groq-gw`, `gemini-gw` | `provider-gw/gw.py` (generic) | listing with `ID_PREFIX`, `PATH_PRE`, last-good cache |
| `cloudflare-gw` | `cloudflare-gw/gw.py` (dedicated) | Workers AI listing from the REST search endpoint, rewritten as OpenAI `/v1/models`: id prefix `cloudflare/`, property mapping (`context_length`, `pricing`, `reasoning_parameters`), free-plan / deprecated / `-lora` filters, last-good cache |
| `qwencloud-gw` | `qwencloud-gw/gw.py` (dedicated) | QwenCloud Token Plan gateway: chat listing `*/models`→`/compatible-mode/v1/models` (id prefix `qwencloud/`, static metadata, non-chat filter, last-good cache, Authorization forwarded) **and passthrough for native media endpoints** (`/api/v1/services/aigc/...`, `/api/v1/tasks/...`, TTS); strips `X-DashScope-Async` from GET (Token Plan rejects it on polling) |
| `reasoning_clamp.py` | litellm callback | `reasoning_effort` policy (no injected default, `x-litellm-reasoning-effort`/`x-reasoning-effort` header wins over the body, per-provider normalization) + fallback policy + semantic-cache opt-in (`Cache-Control`) |
| `headroom_callback.py` | litellm callback | `HeadroomUserClamp` (headroom-ai): comprime **in-process** tool output e messaggi utente strutturati (JSON/CSV) con `compress_user_messages=True`, fail-open (un errore logga un warning e la richiesta prosegue invariata). Tre strati limitano la perdita dei tool output (2026-11-19): (1) gli ultimi `HR_PROTECT_LAST` messaggi (default 6) restano verbatim — il tool output che l'agente sta leggendo e' sempre integro; (2) i tool di lettura (`*file_read*`, `*grep*`, `*glob*`, …) sono esclusi dal path lossy perché AiderDesk manda nomi qualificati (`power---file_read`) che i default upstream non matchano; (3) i messaggi `user` che sembrano dump di log restano protetti (`ProtectRecentAndLogs`). **Quarto strato (2026-11-24): regime scelto per richiesta.** Riprodotto in container su un trascritto agentico di 12 turni (34 993 token di log nei tool output): il regime upstream lo riduceva a 3 742 token (-89 %) sostituendo 11 tool output su 12 con `[N lines omitted … hash=…]`, e i tre strati coprivano solo ~1,5 turni. Ora le richieste **agentiche** (`tools`/`functions` nel body, oppure storia con `role: tool`, `tool_calls`, `function_call`, o Responses `function_call_output`) usano `mode="agent"` di headroom (lossless con `verify_lossless`: nessun marcatore, nessuna rimozione — misurato: stesso trascritto 34 993 → 34 993, e in questo stack headroom comprimeva *solo* dump di log e array JSON, quindi il regime lossless costa ~0); le altre (chat, log analysis, RAG) tengono il regime lossy di prima con `compress_user_messages=True`. Override: header `x-headroom-mode: off / lossless / lossy`, poi `HR_MODE` (globale), poi `HR_AGENT_MODE` (default `lossless`). Ogni richiesta lascia una riga `[headroom] <mode> <model>: N -> M tok` (prima non c'era **nessuna** riga headroom, quindi non si distingueva "non comprime" da "fallisce in silenzio"). Prosa e codice restano intatti e **Kompress/ML non e' installato** (nessuna AI locale). litellm 1.109 rifiuta il path alla classe (serve un'istanza, come `rclamp`) e invoca l'hook solo se `async_pre_call_hook` e' definito nella classe concreta: per questo la sottoclasse lo ri-dichiara. Senza `transformers` il callback registra la **stima** come backend tokenizer HuggingFace (`_force_estimation_without_transformers`): headroom 0.41.0 importa `transformers` fuori dal `try` e per i modelli qwen/deepseek/llama l'eccezione annullava l'intera compressione ("Compression failed … No module named 'transformers'") |
| `Dockerfile.litellm` | build di `litellm-headroom:local` | litellm upstream **+ headroom-ai** nel venv `/app/.venv`. litellm resta pinnato alla versione del base image (headroom-ai lo aggiornerebbe: senza constraint pip passa 1.109.0 → 1.109.1). Buildata da `manage-docker` (e a mano con `docker compose build litellm`) |
| `llmtrim` (external) | `/opt/docker/compose/llmtrim` | **disattivato il 2026-11-14** — nessun hop proxy tra litellm e i provider |

## How wildcard routing works

Each provider is exposed with **a single wildcard** entry in `model_list`:

```yaml
- model_name: groq/*
  litellm_params:
    model: openai/*          # the capture replaces "*" with the native id
    api_base: http://groq-gw/openai/v1
```

- Public name `groq/openai/gpt-oss-120b` → the upstream receives the native
  id `openai/gpt-oss-120b` (the capture strips the prefix).
- With `litellm_settings.check_provider_endpoint: true`, `/v1/models` and
  `/model/info` expose the endpoint's **real** model list: if a provider's
  models change, litellm stays up to date (essential for `openrouter/*`,
  whose list follows the upstream).

### Why the gateways exist

LiteLLM (v1.104.0) has four behaviors the gateways work around:

1. **Listing always hits `{origin}/v1/models`**, ignoring the api_base path
   → different path schemes need `PATH_PRE` (Groq: `/openai`,
   Gemini: `/v1beta/openai`, OpenRouter: `/api`).
2. **Rename of ids whose first segment matches a known provider**
   (`openai/...`, `deepseek/...`, ...) in the listing → the gateway prefixes
   ids with `ID_PREFIX` (e.g. `groq/`, `cloudflare/`): the rename no
   longer fires and the capture restores the native id at runtime
   (`openrouter/` is mandatory: OpenRouter ids contain slashes and the
   `:free` suffix).
3. **Single timeout** (httpx, connect included) → "PC off" cannot be
   distinguished from "PC on with a huge model loading":
   `llama-gate` solves it (503 in ~2s if the PC doesn't answer TCP/TLS,
   otherwise a transparent pipe so litellm can wait up to 30 min).
4. **One `api_key` per deployment** → an upstream with its **own** secret
   cannot be authenticated without copying that secret into this repo. The
   gateway can read it from the upstream project's `.env`
   (`UPSTREAM_KEY_FILE` + `UPSTREAM_KEY_NAME`, re-read every 60s) and
   **replaces** litellm's placeholder `Authorization: Bearer dummy`.
   Opt-in and currently unused: every live gateway keeps passing the
   client's header through (groq, gemini, openrouter, cloudflare).

### Last-good cache (provider-gw, `MODELS_CACHE=1`)

For upstreams that can be briefly unreachable: if `/models` fails, the
gateway serves the **last valid model list** saved on disk (header
`X-Models-Cache: stale`). Models remain visible in litellm even when the
endpoint is down. Each gateway has its **own** cache file
(`/cache/<id-prefix>-models.json`).

### Cloudflare Workers AI (`cloudflare-gw`)

Workers AI is the one upstream whose listing cannot be proxied by the
generic gateway:

- **No OpenAI-compatible listing.** `GET /ai/v1/models` answers
  `7001 "GET not supported for requested URI"`; chat (`/ai/v1/chat/completions`)
  is OpenAI-compatible (streaming included), the *catalogue* is not. It only
  exists at `GET /ai/models/search`, REST + paginated, with metadata nested in
  `properties[]`.
- **Requested path.** `cloudflare-gw` rewrites `GET /v1/models` (and
  `/models`) into the search call, then maps the result to the same shape
  litellm and `reasoning_clamp` already consume from every other provider:

  | Workers AI property | Listing field |
  |---|---|
  | `id` (native `@cf/vendor/model`) | `id` with `ID_PREFIX` prepended |
  | `properties.context_window` | `context_length` |
  | `properties.price` (per-M USD, list of `{unit, price}`) | `pricing.prompt/completion` (USD per token) |
  | `properties.reasoning_effort.supported_efforts` | `reasoning_parameters.efforts` |

  Because the listing carries `context_length`, the per-model context window
  reaches `_DYN_CTX` on the litellm side: the `model_info` ceiling on the
  `cloudflare/*` wildcard is only a pre-sweep fallback.
- **Passthrough.** Everything except the listing is forwarded untouched (body,
  query string, SSE): the wildcard capture strips `cloudflare/` and litellm
  strips the provider prefix `openai/`, so Workers AI receives the native
  `@cf/vendor/model` id. `@cf/...` does not collide with any known litellm
  provider, so no rename corruption (unlike OpenRouter).
- **Filters (account-dependent).** `cloudflare-gw` drops from the listing:
  models with `require_workers_paid=true` (a Workers **Free** account gets
  `403 "not available on the Workers Free plan"`), models whose
  `planned_deprecation_date` is already past (`5028 "Model has been
  deprecated"`), and `-lora` deployments (LoRA bases, not general purpose
  models). Knobs: `DROP_PAID`, `DROP_DEPRECATED`, `DROP_LORA` (`0` disables).
  On a paid account set `DROP_PAID=0`.
- **`reasoning_effort` is validated per model and the 400 is hard.**
  `gpt-oss-120b` rejects `xhigh`, `qwen3.8-27b` rejects `high`, models without
  `supported_efforts` still accept a varying set. `reasoning_clamp` therefore
  sends the parameter **only** when the listing exposes `supported_efforts`,
  after normalizing the requested value to it (`xhigh`/`max` → the model's top
  valid value); without a published list the parameter is removed and the
  Cloudflare default applies. No static `reasoning_effort` is set in
  `litellm_params`, and none is sent unless the client or the
  `x-litellm-reasoning-effort` header asks for it.
- **Cache.** Last-good listing is written *after* the mapping (ids already in
  public form) and served with `X-Models-Cache: stale` when Cloudflare is
  unreachable (`MODELS_CACHE=0` disables).

### QwenCloud Token Plan (`qwencloud-gw`)

QwenCloud's Token Plan catalogue (`token-plan.maas.qwencloudapi.com`) cannot
be proxied by the generic gateway. Reasons, all verified on 2026-12-17:

- **Listing path.** litellm asks `{host}/v1/models` and ignores the api_base
  path (`_fetch_model_ids` in `litellm/llms/openai/chat/gpt_transformation.py`);
  `token-plan.maas.qwencloudapi.com/v1/models` is a **404**. The catalogue
  lives at `/compatible-mode/v1/models` (25 models on 2026-12-17).
- **Public ids.** every id is prefixed with `qwencloud/` in the listing; the
  wildcard capture strips it, so QwenCloud receives the native id (no slashes
  in QwenCloud ids, so no rename corruption).
- **Listing shape.** upstream returns **only** `id`/`created`/`object`/
  `owned_by`: no context, modalities, effort vocabulary or model type. The
  gateway adds static per-model metadata from the QwenCloud docs (verified
  2026-12-17):

  | QwenCloud field (docs, injected by gw) | Listing field |
  |---|---|
  | `id` | `id` with `qwencloud/` prepended |
  | Context Window | `context_length` (→ `_DYN_CTX`) |
  | Maximum Output | `max_output_tokens` |
  | Input modalities | `supports_vision` / `supports_video_input` |
  | `reasoning_effort` valid values | `reasoning_parameters.efforts` (→ `_DYN_EFFORTS`) |

- **Path.** `api_base` is `http://qwencloud-gw/compatible-mode/v1`, so
  `chat/completions` passes through **untouched**; only `*/models` (litellm's
  `/v1/models` and `_fetch_pattern_models`' `{api_base}/models`) is rewritten.
- **Filter.** `FILTER=1` (default) drops the non-chat models: image
  (`wan2.7-image*`, `qwen-image-*`), video (`wan3.0-video`, `happywan*`),
  audio/tts/asr/realtime (`qwen-audio-*`), plus `decision-model` — none can
  be served by a `mode: chat` wildcard. 16 chat models remain (`FILTER=0`
  lists them anyway).
- **Auth.** the listing requires the API key (**401** without): the client
  `Authorization` is forwarded to `/models` as well.
- **Cache.** last-good listing written *after* the mapping in
  `/cache/models.json`, served with `X-Models-Cache: stale`
  (`MODELS_CACHE=0` disables).
- **`reasoning_effort` is per model and the 400 is hard.** `qwen3.8-*`:
  `low/medium/xhigh`; `qwen4-max`: `low/high/xhigh`; `glm-5.4`/`glm-5.3`:
  `low/high/max`; `glm-5.2` and `deepseek-v4-pro`: `high/max`;
  `deepseek-v4.1-flash-1017/1214`: `high/max`; `deepseek-v4.1-flash` and
  `deepseek-v4-pro-0813`/`deepseek-v4-flash-0731`: `low/high/max`. Unsupported
  values return `invalid_parameter_error`. `reasoning_clamp` normalizes on
  `_DYN_EFFORTS` and **removes** the parameter for models known from the
  listing with no vocabulary.

#### Media generation (explicit deployments, native DashScope adapters)

Token Plan media does **not** live on `/compatible-mode/v1` and is not exposed
by the chat wildcard (`FILTER=1` drops it). Six **explicit** deployments use
litellm's native `dashscope/*` adapters — no media wildcard, because the
`dashscope` provider expands wildcards from litellm's bundled catalogue and
ignores `api_base` (would list ~87 bogus names). All calls go through
`qwencloud-gw` as a passthrough:

| Public name | Native endpoint (Token Plan) | litellm route |
|---|---|---|
| `qwencloud-image/qwen-image-3.0-pro` | `/api/v1/services/aigc/multimodal-generation/generation` | `/v1/images/generations` and `/v1/images/edits` (the same endpoint; edit passes the source image in `input.messages`) |
| `qwencloud-image/wan2.7-image`, `qwencloud-image/wan2.7-image-pro` | same | `/v1/images/generations` |
| `qwencloud-video/wan3.0-video`, `qwencloud-video/happywan` | `/api/v1/services/aigc/video-generation/video-synthesis` + `/api/v1/tasks/{id}` polling | `/v1/videos`, `/v1/videos/{id}`, `/v1/videos/{id}/content` |
| `qwencloud-tts/qwen-audio-3.0-tts-plus` | `/api/v1/services/audio/tts/SpeechSynthesizer` | `/v1/audio/speech` |

- `api_base` for image is the full native URL (the DashScope image adapter
  uses it verbatim); for video and TTS it is `http://qwencloud-gw` (the adapter
  appends the native path). Auth is the same `sk-sp-...` Token Plan key.
- **Gateway quirk (verified 2026-12-17):** the DashScope video adapter sends
  `X-DashScope-Async: enable` on every call, including the status polling
  `GET /api/v1/tasks/{id}`; Token Plan rejects that header on a GET with
  **403 `AccessDenied: current user api does not support asynchronous calls`**.
  `qwencloud-gw` strips `X-DashScope-Async` from GET requests (the create POST
  still carries it).
- `happywan` resolution cannot be overridden through litellm: its cost-map row
  has no resolution tiers, so the adapter rejects `resolution`; omitting it
  uses the upstream default (1080P).
- `reasoning_clamp` treats `qwencloud-image/`, `qwencloud-video/` and
  `qwencloud-tts/` as media: **no fallback** and never cascade workers.
- Tests (2026-12-17): TTS MP3 2.3s; `qwen-image-3.0-pro` generation 30s and
  edit 60s; `wan2.7-image`/`-pro` 14/39s; `wan3.0-video` (480P, 2s) and
  `happywan` (2s) create/poll/download MP4 OK.

### Quota notices served as a 200

Several free backends enforce per-IP quotas but answer **HTTP 200** with the
quota text as the assistant message (`该ip请求过多… 60 次/ora`, seen on free
backends). To litellm that is a *success*: no retry, no fallback, and the
client gets unusable text instead of an answer.

* **litellm side (`reasoning_clamp`)**: `async_post_call_success_hook` looks at
  the first `UPSTREAM_NOTICE_SCAN_CHARS` (300) chars of a non-streaming answer
  and turns a notice into a **429** with an explicit message; in streaming the
  same check runs on the first chunks from
  `async_post_call_streaming_iterator_hook`, which drop the garbage and emit a
  single explicit chunk (the SSE status is already gone at that point). Normal
  responses pass through untouched.

### Quarantine of models that keep breaking (`reasoning_clamp`)

A model that fails repeatedly (rate limit, 5xx, timeout, connection error, or
a quota notice served as a 200) is temporarily **hidden from the listings** so
that an external client does not pick it, and the compaction cascade stops
using it as a worker. One sliding-window counter per **public model name**,
fed by both client requests (`async_post_call_failure_hook`) and the internal
cascade attempts:

| Knob | Value | Meaning |
|---|---|---|
| `QUAR_FAIL_THRESHOLD` | 3 | failures inside the window |
| `QUAR_FAIL_WINDOW_S` | 600 | sliding window (10 min) |
| `QUAR_BASE_S` | 900 | first quarantine: 15 min |
| `QUAR_MAX_S` | 21600 | escalation cap: each relapse doubles it, up to 6 h |

Effects and guarantees:

* the name disappears from `/v1/models`, `/model/info` and
  `/model_group/info` (and `/v1/models/{id}` answers 404) through
  `async_filter_listed_models`; it comes back **by itself** when the TTL
  expires — no config change, the wildcard stays;
* it is **not** chosen by `_worker_pool` while quarantined (no wasted hop);
* it is still **callable** if a client asks for it explicitly: hiding is not
  blocking, so a healthy model is re-enabled by its first success
  (`_quar_note_ok`) without waiting for the TTL;
* only provider faults count — 400/401/404 and context-overflow are our
  errors and never quarantine a model;
* `auto` and every `*/auto` are **never** quarantined (nor counted): they are
  the fallback by definition, hiding them would empty the fallback list;
* state is in RAM only: a litellm restart clears all quarantines.

## Media models (llama-swap image / video / audio)

Since 2026-10-16 llama-swap also serves **image generation, video
generation, TTS and music** models. They are exposed by **four partial
wildcards** that follow llama-swap's listing live — there is no per-model
entry, so adding/removing/renaming a model in llama-swap makes it
appear/disappear here without touching this config:

| wildcard | upstream endpoint | native ids (listing 2026-10-16) |
|---|---|---|
| `llama-swap/img-*` | `POST /v1/images/generations` | `img-edit-qwen`, `img-flux-dev`, `img-flux-schnell`, `img-qwen-image`, `img-sdxl-light`, `img-zimage-turbo` |
| `llama-swap/vid-*` | `POST /v1/images/generations` | `vid-ltx25`, `vid-wan22-14b`, `vid-wan22-5b` |
| `llama-swap/tts-*` | `POST /v1/audio/speech` | `tts-chatterbox`, `tts-kokoro`, `tts-pocket`, `tts-qwen3`, `tts-supertonic`, `tts-voxcpm2`, `tts-voxtral` |
| `llama-swap/music-*` | `POST /v1/audio/speech` | `music-ace-step`, `music-minimax3`, `music-stable-audio` |

Public name `llama-swap/img-flux-dev`; the upstream receives the **native**
id `img-flux-dev` (`PatternMatchRouter` capture → `openai/img-flux-dev`, then
the `openai` provider strips its own prefix). Same `llama-gate` as the chat
models: PC off → 503 in ~2s, huge model loading → up to 30 min.

- **The `llama-swap/` prefix is mandatory**: `get_known_models_from_wildcard`
  does `split("/", 1)` and expands **nothing** without a `/`.
- **Video goes through the image endpoint**: llama-swap has no `/v1/videos`
  (it would 404, and the OpenAI video route is async/`Sora`-shaped);
  stable-diffusion.cpp serves video from `/v1/images/generations` too.
- **The chat models of llama-swap keep their unprefixed names**
  (`local-model`, `small-model`, `embedding-model`), with their explicit
  entries and real contexts — that is why a single `llama-swap/*` wildcard is
  *not* used: it would swallow them too.
- **No fallback** (user request 2026-10-16) — see the fallback policy below.
  They are also **excluded from the context-cascade worker pool**
  (`_worker_pool`), where their local-hardware tier would otherwise put them
  first in line as compression workers.
- `mode` in `model_info` (`image_generation` / `audio_speech`) documents the
  use for listings/UIs/cost tracking; the **endpoint is chosen by the route
  the client calls**, not by `mode`.
- Voices are per model: `GET /v1/audio/voices?model=<id>` on llama-swap
  (e.g. `tts-kokoro` → `["if_sara","im_nicola"]`).

## Fallback policy

**`small-model` is not the universal fallback any more** (user request
2026-10-25, still true for every chain not listed below). It remains a
standalone model that can be called directly with **no** fallback. Since
2026-11-24 it is the **local step** of two chains only:
`synthetic/syn:small:text` and `synthetic/syn:small:vision` (identical
chains). Since 2026-12-07 (user request) it is a hop of `hybrid-small-model`
only — `syn:small:vision`, then `small-model` — and it left `hybrid-model`
entirely on 2026-12-06 (no longer a member, no longer a chain step). When a
chain is exhausted, the upstream error reaches the client unchanged.

Chain **2026-12-07**: the first hop after the member is a **retry on the
vision twin** (`syn:small:vision`) — the member already tried its own variant
(`syn:small:text` on text, `syn:small:vision` on image), so repeating the same
model would add nothing. `syn:small:vision` is the only other small
deployment (different upstream, **own** cooldown) and serves text too: on a
text request it is the net that saves a request whose attachment the media
classifier missed (a text-only model would answer 400).

Group chains since **2026-12-07** (user request), after the member chosen by
the router, in order:

* `hybrid-model`: `syn:large:text` (member) → `local-model` → free reserves →
  `syn:large:vision` (last resort, the most expensive model of the stack).
* `hybrid-small-model`: text requests start on `syn:small:text` (member) and
  image requests on `syn:small:vision` (member) → `syn:small:vision` (retry)
  → `small-model` → free reserves → `syn:large:text` → `syn:large:vision`. On
  a media request every step that does not declare that media is dropped by
  the filter below (so `syn:small:text` never enters an image request).

`HYBRID_CHAIN_TEXT`/`HYBRID_CHAIN_VISION` both are `local-model` now (they
differ only if the two chains diverge again); the expensive tail is
`HYBRID_CHAIN_TAIL` / `HYBRID_SMALL_TAIL`.

### Media (image, file, audio, video) in the chains

Since **2026-12-07** the chains are **media-aware**, and there are two layers:

1. **`_request_media()`** classifies what the request carries — `image`,
   `file` (chat `file`, Responses `input_file`, Anthropic `document`),
   `audio`, `video` — sniffing the data-URL MIME too (a PDF inside
   `image_url` is a *file*, not an image). Before this, only `image_url` /
   `input_image` were seen: a `file` part was classified as text, the
   text-only member was chosen and every hop rejected it.
2. **`_can_take()` / `_declares_media()`** drop any chain step that does not
   **explicitly** declare that media (`supports_vision`,
   `supports_pdf_input`, `supports_audio_input`, `supports_video_input` in
   `model_info`, or the listing modalities in `_DYN_MEDIA`). Silence is not a
   promise: `cloudflare`/`groq` publish no modalities, and a text-only model
   on a file/image is a guaranteed 400. `syn:large:vision` therefore
   **must** keep `supports_vision: true` in `config.yaml`, or the tail is
   dropped exactly when an image needs it.

**Image parts are normalized before the call** (`_inline_file_parts`,
pre-call hook, since 2026-12-07). AiderDesk sends an uploaded PNG as
`image_url` with `data:application/octet-stream`; every upstream rejects it
(`Image type application/octet-stream not supported`). The hook now sniffs the
**magic bytes** (`png/jpeg/gif/webp/bmp/tiff`), rewrites the data-URL MIME and
leaves a real image part for the vision models. A document inside an
`image_url` (PDF/text) becomes text, a binary becomes an honest note. This
also keeps `_request_media()` honest: an `image_url`/`input_image` part is
`image` unless its MIME is a **document**, so `file` (which no deployment
declares via `supports_pdf_input`) no longer sneaks into an image request and
empties the chain.

**Files are inlined before the call** (`_inline_file_parts`, pre-call hook).
No upstream of this stack reads a `file`/`input_file`/`document` part —
measured 2026-12-07 with one 44-byte `.py` sent as `application/octet-stream`:
synthetic → 400 `Input contains unsupported content types`; llama-server chat
→ **200 with the attachment silently dropped**; llama-server `/v1/responses` →
400 `content parts of type 'input_file' are not supported (text and images
are)`; openrouter → 402 (`$0.50` balance required for files); gemini /
cloudflare / groq → 400. So the hook turns the part into **text** (PDF via
`pypdf`, text files as-is, an `image/*` payload into a real image part) or,
when it cannot be read, into an honest `<file name=... type=... bytes=...>`
note. After that the request is plain text and *any* model — text-only
included — serves it; there is no `supports_pdf_input` step to hunt for,
because none declares it.

Local Ollama was **removed from the whole stack**: its model from the
`syn:small:*` chains on 2026-11-24 (user request: "we use just small-model from
llama-swap"), then the last remnants — the `ollama/*` wildcard and the
`ollama-gate` / `ollama-gw` services — on **2026-11-25**. There is no local
Ollama endpoint left anywhere in this stack.
**`ollama-cloud/*` (ollama.com) is a separate cloud provider**, never routed
through a local gateway, and is untouched.

The cheap stack on the Orange Pi (`cheap/auto`, plus `embedding-model-cheap`)
is **not** part of any chat chain: it is an extra set of endpoints (user
request 2026-11-25 explicitly rejected a `hybrid-model` hop: a 16384-token
context and a slow CPU must not delay the cloud fallbacks). Since 2026-11-30
the wildcard is gone and only the orchestrator is exposed (user request).
Since **2026-12-07** (user request) the free-reserve chain that protected
`cheap/auto` was **moved**, not duplicated, onto the public alias
`hybrid-cheap-model`: the alias starts on the Pi and only on failure hops to
the free cloud pools, while `cheap/auto` called directly is the **raw**
endpoint with no fallback. See *Hybrid cheap model* below.

- **`synthetic/*`** → **no fallback** (user request 2026-10-28: `local-model`
  removed from every `synthetic/*` chain, right after `small-model` on
  2026-10-25). Only the three exact chains below remain.
- **`synthetic/syn:small:text`** → **`small-model`** →
  **`openrouter/free`** (user request 2026-11-24; since 2026-10-14
  `syn:small:vision` has the *identical* chain).
  `small-model` (llama-swap on the same PC, behind `llama-gate`, one request at
  a time) comes **first**: it answers when the cloud is out of quota or 429s,
  and 503s in ~2s when the PC is off, so the free cloud step is reached
  immediately. Its real context is 65536 (since 2026-12-06; 81920/98304
  earlier the same day, 196608 before), so
  a larger prompt can 400 here —
  one wasted hop, the chain continues. The **free cloud** model is the safety
  net. `small-model` is a plain config deployment; `openrouter/free` is a
  **concrete name resolved by the `openrouter/*` wildcard** in the model_list
  (litellm `get_model_list` → `_get_wildcard_deployments` →
  `PatternMatchRouter.route`), **not** a fictional prefix.
- **`synthetic/syn:small:vision`** → **`small-model`** →
  **`openrouter/free`** — the *identical* chain of
  `synthetic/syn:small:text` (user request 2026-10-14: same steps, same order;
  defined as an alias so the two cannot diverge again). `small-model` declares
  `supports_vision: true`, so the local step serves vision input too.
- **`synthetic/hf:nomic-ai/nomic-embed-text-v1.5`** (embedding served by
  synthetic.new on `/v1/embeddings`, user request 2026-10-04) →
  **`embedding-model`** (llama-swap: Qwen3-Embedding-0.6b on CPU, context
  4096, 1024-dim vectors, same `llama-gate` as the other local models). Single target: the
  other llama-swap models are chat models and would 400 on an embeddings
  request, so there is no further step.
- **`local-model`** itself (requested directly) → **no fallback** (user
  request 2026-10-25: `small-model` removed from every chain).
- **`small-model`** (requested directly) → **no fallback of its own**: it is a
  *step* of the chains above, not a chain owner, so a call addressed to it
  never hops.
- **`embedding-model`** (requested directly) → **`embedding-model-cheap`**
  (user request 2026-11-25): the *same* model (Qwen3-Embedding-0.6B,
  1024-dim) served by the Orange Pi, so embeddings keep working while the PC
  is off. Still an embedding-only target — a chat model would 400. This is
  also wired statically in `router_settings.fallbacks` because the Redis
  semantic cache embeds from an **internal** `aembedding()` call with no
  per-request kwargs: see *Semantic cache* below.
- **`hybrid-cheap-model`** (public alias → `cheap/auto`, user request
  2026-12-07) → **`cheap/auto`** (Orange Pi orchestrator, 16384) → **free
  reserves** (`_cheap_reserves`: one healthy free name per pool —
  `openrouter/free`, `ollama-cloud`, `groq`, `gemini`, `cloudflare`). This is
  the chain that until 2026-12-06 lived on the `cheap/` prefix (introduced
  2026-11-29 after the Open WebUI incident: `cheap/auto` → llama-server 500
  "Failed to parse tool call arguments as JSON" and four identical retries on
  the Pi): a dead Pi or a llama-server 500 no longer reaches the client.
- **`cheap/auto`** (Orange Pi orchestrator, called directly) → **no
  fallback**: since 2026-12-07 it is the **raw** endpoint of the Pi (user
  request) — the reserve chain moved to `hybrid-cheap-model` above, so a
  failure surfaces to the client unchanged.
- **`llama-swap/*` media models** (`img-*`, `vid-*`, `tts-*`, `music-*`) →
  **no fallback at all** (user request 2026-10-16). An image, a video, a
  speech sample or a music track cannot be produced by a chat model, so any
  hop in a chain could only 400 upstream — and would silently turn a failed
  generation into a bogus chat answer. The callback returns `[]` for **every**
  `llama-swap/...` name, so no config catch-all can pull in a chat model (the
  per-request `fallbacks: []` overrides it); a generation error surfaces as-is.
  The same prefix check keeps these models out of the context-cascade
  **worker pool** (`_worker_pool`), where their local-hardware tier would
  otherwise rank them first as compression workers.
- **Everything else** (`groq/*`, `gemini/*`, `cloudflare/*`, `qwencloud/*`,
  `qwencloud-image/*`, `qwencloud-video/*`, `qwencloud-tts/*`,
  `openrouter/*`, `openrouter/free`, `ollama-cloud/*`, and any future prefix)
  → **no fallback** (the three qwencloud media prefixes are also excluded
  from the cascade worker pool).

⚠️ Fallback keys in litellm do **not** support wildcards
(`get_fallback_model_group`: exact match / provider-stripped / `"*"` only),
so the per-model policy is implemented in the `reasoning_clamp.py` callback
via **per-request** `litellm_params.fallbacks`, which override the config
list (`router.py`: `kwargs.get("fallbacks", self.fallbacks)`).
The config catch-all `"*": ["small-model"]` was **removed** (2026-10-25); the
callback sets an explicit `fallbacks` list (often empty) on every request.

## Hybrid model (`hybrid-model`)

One endpoint that spreads the load over four deployments, **quality-first**
(`small-model` left the pool on 2026-12-06, user request):

| Member | Context (input) | Vision | Priority |
|---|---|---|---|
| `synthetic/syn:large:text` | 524288 | yes | tier 1 — primary |
| `local-model` | 196608 | yes | tier 1 — secondary (only while the PC is online/healthy) |
| `synthetic/syn:small:text` | 196608 | **no** | tier 2 — text requests only (no healthy tier 1) |
| `synthetic/syn:small:vision` | 262144 | yes | tier 2 — image requests |

Tier 2 is **capability-dependent** (user request 2026-11-24). Text requests:
`syn:small:text`. Image requests: `syn:small:vision`. Tier 1
is not skipped for images — both its members declare `supports_vision: true`,
so quality still goes first and the vision branch takes over when tier 1 is
down or out of quota. `gemini/models/gemini-flash-latest` is **no longer a
member**: it comes back as a dynamic free reserve from the `gemini/` pool.

**Group name vs public name.** `router_settings.routing_groups` defines a
`hybrid-model-pool` group (`routing_strategy: least-busy`) and
`router_settings.model_group_alias` maps the public name
`hybrid-model → hybrid-model-pool`. The split is required by the listings:
`/model/info` — the endpoint **AiderDesk** reads to enumerate models — only
contains deployments (`registry.all()`) and **alias rows**; a routing group
never shows up there. With the public name on the group, `hybrid-model` existed
in `/v1/models` (OpenWebUI lists it) but was invisible to AiderDesk. A group
whose name is also a deployment or alias is *shadowed* by it (litellm warns
`group_name ... is shadowed ... not callable until renamed`), and a self-alias
emits no rows at all — measured on 1.111.

**Tiers are callback policy, not `routing_strategy: priority`.** The native
priority strategy picks **at random** inside a tier and forbids
`routing_strategy_args`, so the tier is chosen by
`async_filter_deployments` in `reasoning_clamp.py`: while at least one tier-1
member (`syn:large:text`, `local-model`) is healthy the filter returns only
those, **ordered by priority**; the tier-2 members above (text or vision set,
depending on the request) enter only when no tier-1 member is healthy (log:
`[reasoning_clamp] hybrid-model: N/M membri tier1 sani ... spill al tier 2
testo|vision`). Tier 2 is a
**quality fallback, not a load spill**: overlapping requests never push a
conversation onto a *smaller* model, they only split inside tier 1. The order is imposed
in the filter (`by_name` over the priority tuples), never inherited from
`healthy_deployments`: litellm lists them in *config* order, and depending on
that order — rather than on `HYBRID_TIER1` — is how `local-model` would end up
the primary by accident. The same hook drops
deployments declaring `supports_vision: false` (`syn:small:text`) when the
request carries an image; the filter receives the **group** name (litellm
resolves the alias before selection).

**No rotation: affinity when idle, weighted split under load.** Two rules,
both in `async_filter_deployments`:

* **Idle (in-flight counts all 0)** — the filter returns the whole tier and
  `least-busy` picks the *first* minimum in `_least_busy_index()`
  (`litellm/router_strategy/least_busy.py`). Sequential traffic — the normal
  coding-agent case — therefore always lands on `syn:large:text`, so **every
  turn of a conversation stays on the primary** and its prompt cache stays
  warm. The old per-request rotation (`_HYBRID_RR`) distributed ties but
  changed the model on every turn, which is exactly what broke prompt caching
  and re-billed full prompts; it has been removed.
* **Busy (at least one in-flight count > 0)** — the filter **narrows the list
  to a single winner**: the minimum of `(in-flight + 1) / weight`, with
  `HYBRID_SPLIT_WEIGHTS = {syn:large:text: 0.6, local-model: 0.4}`. Two
  overlapping requests therefore go one each, three go 2+1, and sustained
  concurrency converges to **60/40** in favour of the primary. `least-busy`
  still does the accounting, so retries, cooldowns and streaming completions
  behave exactly as before.

The in-flight numbers are **read, not maintained**: `_hybrid_inflight()` reads
the same `{group}_request_count:{deployment_id}` keys that `least-busy` itself
increments (`local_only`, single uvicorn worker), so there is no counter of our
own to drift and no completion hook to get wrong when a stream is cancelled. If
the cache is unreachable the filter returns the plain tier (fail-open) and
`least-busy` splits evenly as before. When the filter does pick the secondary,
it logs
`[reasoning_clamp] hybrid-model: split pesato -> local-model (in-flight
syn:large:text=1, local-model=0)`.

**Group context is pinned to 196608** (`PINNED_CONTEXT`), the smallest real
member window: `/v1/models` reports the *widest* limit of a group (and here it
reports 196608/131072 via `register_model`, the group's real ceiling), while
`/model/info` reports the *narrowest* across the alias rows (196608/131072) —
the same honest number for compaction. Sizing the cascade on 524288 would push prompts past
`syn:small:text`'s window and produce 400s upstream.

**Compaction chain**: `small-model` then `synthetic/syn:small:text`
(`COMPACTOR_OVERRIDE`) — the local worker first, the synthetic one when the PC
is off.

**Free reserves** — pools `openrouter/*` (free ids only: `openrouter/free` or
`*:free`), `ollama-cloud/*`, `groq/*`, `gemini/*`, `cloudflare/*`, in that
order — are **not** group members (a wildcard member resolves to the literal
pattern and sends `model="*"` upstream, a 400). `reasoning_clamp` picks **one
healthy concrete id per pool** per request (skipping quarantined models, 402
quota-out models, non-chat/media models, contexts too small for the prompt and
models that do not declare vision on an image request), so the reserve ladder
is five different providers instead of five ids of the same one, and passes
them as **per-request `fallbacks`**: they only fire once the whole group is
exhausted. The chain in front of them is `local-model` (the same for text,
image and file requests); **after** the reserves comes `syn:large:vision` —
the last resort, the most expensive model of the stack (user request
2026-12-07). `syn:small:text` and `small-model` are not steps of this chain
any more (they left on 2026-12-06).

**Cooldowns**: every member carries `allowed_fails_policy` (503/429/timeout/
5xx → 1 allowed fail) and `cooldown_time: 45`, so one infrastructure failure
moves the request to another member instead of burning the global retries on a
dead one.

## Hybrid small model (`hybrid-small-model`)

Smaller variant of the group above (user request 2026-12-03): same machinery
(internal `routing_group` + public alias, priority imposed by
`async_filter_deployments`, per-request free reserves), but **without**
`syn:large:text` and **without** `local-model` — neither as members nor as
chain steps.

| Member | Upstream | Context (input) | Vision | Role |
|---|---|---|---|---|
| `hybrid-small/syn:small:text` | `openai/syn:small:text` | 65536 | **no** | text requests |
| `hybrid-small/syn:small:vision` | `openai/syn:small:vision` | 65536 | yes | image requests |

(The member limits were lowered to 65536 on 2026-12-06; the twins upstream
would take more, but the group promises only what its full path — chain hop
`small-model` included — really serves.)

Flow (user request 2026-12-07): `hybrid-small/syn:small:text` (text) /
`hybrid-small/syn:small:vision` (image) → **`syn:small:vision`** (retry on the
vision twin — its own deployment and cooldown, so it is a real second attempt,
and it serves text as well) → **`small-model`** → free reserves
(`openrouter/free`, `ollama-cloud`, `groq`, `gemini`, `cloudflare`, one healthy
concrete id per pool, media-filtered) → **`syn:large:text`** →
**`syn:large:vision`** (expensive tail, last). On an image request
`syn:small:text` is dropped by the media filter (it declares
`supports_vision: false`). `HYBRID_SMALL_CHAIN_TEXT` and
`HYBRID_SMALL_CHAIN_VISION` are both `(SYN_SMALL_VISION, "small-model")`, the
tail is `HYBRID_SMALL_TAIL`.

**Why two extra deployments.** litellm 1.111 validates `routing_groups` at
startup and refuses a `model_name` that appears in two groups (`routing_groups:
... Each model may belong to at most one group`, measured 2026-12-03: the proxy
did not start). Group rows are the member deployments *renamed* to the group
name, so every group owns its deployments. `hybrid-small/syn:small:text|vision`
point at the **same upstream** as the `synthetic/syn:small:*` twins (same
`api_base`, key and limits) under a different name, so the small pool has its
own ids/cooldowns and `hybrid-model-pool` is untouched.

* `config.yaml`: `routing_groups: hybrid-small-model-pool` (2 members,
  `routing_strategy: least-busy`) and
  `model_group_alias: hybrid-small-model → hybrid-small-model-pool` (needed for
  `/model/info`).
* `small-model` is **not** a member, only a chain hop (`HYBRID_SMALL_CHAIN`,
  after the `syn:small:vision` retry): keeping it out of the pool means
  `least-busy` cannot hand a concurrent request to the single-slot local model
  instead of the primary, and a `small-model` failure is never re-tried as its
  own fallback.
  There is **no weighted split** here (`HYBRID_SPLIT_WEIGHTS` is hybrid-model
  only): strict priority, failover only.
* Context pinned to **65536** (`PINNED_CONTEXT` / `CONTEXT_BY_PREFIX`, user
  request 2026-12-06): the smallest link of the group's path is the chain hop
  `small-model` (65536), so both member limits were lowered to match; the
  `/v1/models` registration publishes the same input and the honest member
  output ceiling (65536).
* `reasoning_effort`: no default is injected; a client/header value is
  normalized per member — the group mixes vocabularies, so no single value is
  safe for every member, and `async_pre_call_deployment_hook` translates it on
  the concrete member of each hop (`xhigh`/`max` → that member's maximum).
* Compaction chain: `small-model` then `synthetic/syn:small:text`
  (`COMPACTOR_OVERRIDE`), same as hybrid-model.
* Cooldowns: inherited from the member entries (`allowed_fails_policy`,
  45 s), unchanged.

## Hybrid cheap model (`hybrid-cheap-model`)

Public name of the cheap-stack chain (user request 2026-12-07). It is **not** a
`routing_group`: it is a `model_group_alias` in `config.yaml` pointing at the
`cheap/auto` deployment (Orange Pi orchestrator), so there is no duplicated
deployment and no tier. litellm resolves the alias **in the router, after the
pre-call hook**, so `reasoning_clamp` still sees the name the client sent and
can give the two names different policies (verified on 1.113: the auth-time
rewrite covers only key/team `router_settings`, not the global config alias).

Flow: `hybrid-cheap-model` → `cheap/auto` (Orange Pi, 16384) → free reserves
(`_cheap_reserves`: `openrouter/free`, `ollama-cloud`, `groq`, `gemini`,
`cloudflare`, one healthy concrete id per pool, filtered by context and
vision). No local step: if the Pi is down, the PC and `synthetic/*` are not
"the cheap stack" and would compete with the machine already serving (rule
2026-11-25). Embedding/media requests are excluded (a chat target would 400).

* `config.yaml`: `model_group_alias: hybrid-cheap-model → cheap/auto` (needed
  for the `/model/info` row; alias-to-self is rejected by litellm).
* Context pinned to **16384** (`PINNED_CONTEXT`), the Pi orchestrator's real
  window: without the pin the alias would fall back to `DEFAULT_CONTEXT`
  (131072), i.e. 8× the real window, and the clamp would let oversized prompts
  through. `/model/info` reports the target limits (16384/8192).
* Entry-point guard: `hybrid-cheap-model` is in `ENTRYPOINT_NAMES`, so a
  failure is never recorded as quota-out/quarantine on the **public** name
  (that would hide it from the model listing while the Pi is only busy); the
  concrete failing member is still tracked separately.
* A call to `cheap/auto` directly returns `fallbacks: []` — the raw endpoint.

## `reasoning_effort` handling

Rule (2026-12-06, supersedes 2026-12-04 / 2026-11-14): **nothing is injected
by default**. If the client sends no `reasoning_effort` and no header asks for
one, the parameter is **not sent** and the model's **own** default applies —
whatever the provider picked (`medium`, `high`, or nothing at all). No default
lives in `config.yaml`.

Per-request override — the **header wins over the body**:

```bash
curl ... -H "x-litellm-reasoning-effort: high"
curl ... -H "x-reasoning-effort: high"           # alias, same behaviour
```

- Header names are matched **case-insensitively**; the value is trimmed and
  lowercased before matching.
- With **both** headers present, `x-litellm-reasoning-effort` wins.
- An **empty** header value is not an override: the body value (if any) still
  applies. To *cancel* a body `medium`, send one of the omit values below.
- It works on every proxy route that runs the pre-call hooks
  (`/chat/completions`, `/v1/messages`, `/v1/responses`, …); verified on
  `/v1/messages` and `/v1/responses` too (`header=max -> clamp-max high`).
- They are plain headers: not forwarded upstream
  (`forward_client_headers_to_llm_api` is off), and litellm keeps them in
  `proxy_server_request["headers"]` because they are not in the secret list.

The special values `default|auto|model|omit|unset|provider-default` force
**omission**: the parameter is removed and the model default applies (useful to
cancel a `medium` sent by the client). `default` is a keyword here, not a
provider value — even a provider that lists `default` (Groq `qwen/*`) never
receives it; `none` is a real value and *is* sent when the model supports it.

Normalization is automatic and **idempotent** (`_normalize_effort`): a value
already in the model vocabulary is kept; `xhigh`/`max` become that model's
**maximum valid** effort; any other value becomes the highest supported value
not above the request (below the floor → the floor); an unknown token is
**dropped** when the vocabulary is authoritative, passed unchanged when the
provider declares none. So a client can always ask `xhigh`: OpenRouter passes
it through, Gemini and Groq receive their `high`, `syn:large:text` keeps it.

**Where it happens** — two passes, both needed:

* `async_pre_call_hook` sees the **public** name the client asked for. For a
  plain model it resolves the provider vocabulary and writes the normalized
  value back into the body. For a routing group (`hybrid-model`,
  `hybrid-small-model`) the member is not chosen yet, so the raw request is
  parked in `metadata.rclamp_effort`.
* `async_pre_call_deployment_hook` runs **per deployment attempt** — first
  choice, retries and every fallback hop — with `kwargs["model"]` already the
  concrete `litellm_params.model` and `api_base` available. It reads the body
  value or `metadata.rclamp_effort`, resolves the provider from the deployment
  (id shape `syn:` / `hf:` / `models/…`, otherwise authoritatively from
  `api_base`: `synthetic.new`, `cloudflare-gw`, `groq-gw`, `gemini-gw`,
  `openrouter-gw`, `ollama.com`) and normalizes against that member's
  vocabulary. It is the last writer before the request leaves.

The second pass sees an already-normalized value and returns `keep`, so the
construction never drifts. `cloudflare/*` and `groq/*` are **strict** (hard
400) and the rule applies on deployment hops too: when no vocabulary is
published *and* the deployment points at one of them, the parameter is
**removed** rather than passed.

| Provider | Vocabulary | Notes |
|---|---|---|
| `synthetic/*` | live listing (`reasoning_parameters.efforts` → `_DYN_EFFORTS`) with the static `EFFORTS_BY_MODEL` fallback | unknown model / listing not read yet → value passed unchanged |
| `gemini/*`, `models/*` | `high/medium/low/minimal/none` (static; verified 2026-12-06: `xhigh`/`max` are a hard 400 upstream) | `xhigh`/`max` → `high` |
| `groq/*` | `openai/gpt-oss-*`: `low/medium/high`; `qwen/*`: + `none/default` | any other Groq model (`allam-2-7b`, whisper, ...) → parameter **removed** (hard 400) |
| `cloudflare/*` | per model, from the listing `supported_efforts` (cloudflare-gw synthesizes `reasoning_parameters.efforts`) | `xhigh`/`max` → the model's top valid value; **no published list** → parameter removed, Cloudflare default applies |
| `qwencloud/*` | per model, from the listing `reasoning_parameters.efforts` (qwencloud-gw injects it from the QwenCloud docs) | `xhigh`/`max` → the model's top valid value; model known from the listing **without** a vocabulary → parameter removed; listing not read yet → value passed unchanged |
| `openrouter/*`, `ollama-cloud/*` | not declared by the endpoint | value passed **unchanged** (OpenRouter documents `max/xhigh/high/medium/low/minimal/none`) |
| `hybrid-model`, `hybrid-small-model` | resolved per member | the raw value travels in `metadata.rclamp_effort` and `async_pre_call_deployment_hook` normalizes it on the **concrete** `litellm_params.model` of every hop — retries and every fallback hop included |
| everything else (local models, future prefixes) | not declared | value passed unchanged |

Every decision is logged, except a plain body `keep`/`pass`/`omit`. The
`pre_call_hook` line names the model the client asked for plus the source
(`header=` / `body=`); the deployment-hop line names the **concrete** model of
that attempt and no source (the value comes from the body or from
`metadata.rclamp_effort`):

```
[reasoning_clamp] gemini/models/gemini-3-flash-preview: reasoning_effort header=max -> clamp-max high
[reasoning_clamp] synthetic/syn:small:text: reasoning_effort header=xhigh -> clamp-max high
[reasoning_clamp] synthetic/syn:large:text: reasoning_effort header=xhigh -> keep xhigh
[reasoning_clamp] groq/openai/gpt-oss-120b: reasoning_effort header=max -> clamp-max high
[reasoning_clamp] groq/allam-2-7b: reasoning_effort header=high -> drop
[reasoning_clamp] openrouter/free: reasoning_effort header=xhigh -> pass xhigh
[reasoning_clamp] hybrid-model: reasoning_effort header=medium -> normalizzato per-deployment
[reasoning_clamp] openai/syn:small:text: reasoning_effort xhigh -> clamp-max high
```

The last line is the deployment hop (here: a group/fallback repairing the value
on the concrete member). A **header** value always logs, even when it is kept;
a body value logs only when the action is not `keep`/`pass`/`omit`.

Defaults **cannot** live in `litellm_params`: litellm merges those *after*
`async_pre_call_hook`, so a static value would override the normalization (and
the old static `medium` on `openrouter/*` / `ollama-cloud/*` made
`/v1/messages` fail); they were removed from `config.yaml` and
`config.example.yaml`.

### `/v1/messages` (Anthropic route)

litellm 1.109 routes `openai/...` deployments through the **Responses API**
(`{api_base}/responses`) for this route, which synthetic and the local gateways
do not serve: the request dies with `API route not found: '/openai/v1/responses'`
(and is silently masked by a fallback chain, e.g. `syn:small:text` answering
from `openrouter/free`). `LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES: "True"`
in the `litellm` environment keeps that route on chat/completions, which every
upstream here supports (verified: `syn:large:text`, `syn:small:text`,
`GLM-5.3`, `groq/openai/gpt-oss-120b`, `openrouter/free`, `gemini/*` all 200,
served by the requested model).

### `/v1/responses` (Responses route)

Same trap, different switch: this route **does not read `model_info.mode`**
(measured 2026-12-07 with `litellm.aresponses`, with and without
`model_info.mode: chat`). It resolves the OpenAI provider config and calls
`{api_base}/responses`, which no upstream here serves: synthetic, the
OpenAI-compatible `*-gw` gateways and llm-router all answer
`API route not found: '/openai/v1/responses'`. Every hop of the chain died
with that 404, so a `hybrid-model` / `hybrid-small-model` request from
AiderDesk ended on the last free reserve or failed outright — the error
reported on 2026-12-07.

The only switch that route respects is `use_chat_completions_api` (verified:
same call → 200, served by synthetic). `ReasoningClamp._bridge_responses_to_chat`
sets it **per request** when `call_type == "aresponses"`: litellm reuses the
same kwargs on every hop, so the member, the per-request chain and the free
reserves all go through the Responses→Chat bridge (a per-deployment flag would
leave a mixed chain, with the free hops back on `/responses`). Chat
completions and `/v1/messages` are untouched: the flag is read only by the
Responses path. `model_info.mode: chat` stays as the row pin for the other
routes — it is not what makes `/v1/responses` work.

## Context clamp (`max_tokens`)

The context limit is enforced **by the upstream, not by litellm**: on the local
PC the big models are served by **Strata** behind llama-swap, which counts the
prompt with the **real tokenizer** and answers **400** —
`prompt (N tokens) + max tokens (M) exceeds the context (C); requests are
never truncated` — and litellm wraps that 400 as `BadRequestError`. Strata can
shorten `max_tokens` to the room left **itself** (exact, no estimation):
add `"fit_max_tokens": true` to `strata-<model>.json` on `blastpc` (or the
About tab → Model settings in its web page; a prompt that leaves no room at
all is still refused). With
`enable_pre_call_checks: false` litellm performs **no** context check at all,
so a big-prompt request kills the **whole fallback chain**
(`synthetic/*` has no fallback since 2026-10-28; 196608 for `local-model`
since 2026-11-23 and 65536 for `small-model` since 2026-12-06, 131072 floor for the synthetic wildcard — real
per-model contexts via `_window_for`).

`reasoning_clamp.py` therefore clamps `max_tokens` (and
`max_completion_tokens`) to `context − prompt` of the **model the request
was addressed to** (its real window via `_window_for`) — 2026-10-06 user
directive: "la catena di fallback deve tenere conto del contesto da cui il
modello è partito". The chain no longer shrinks the budget to its smallest
member: a large prompt aimed at a 512k model keeps its full headroom, and if
the primary fails while the prompt does not fit a fallback target, that
target 400s and the chain advances (accepted behaviour). The pre-call hook runs **once
per client request** (`proxy/utils.py`), not once per fallback attempt, so the
budget computed on the requested model is **inherited by every fallback
target**. The `litellm_params` defaults (`max_tokens`) are merged into every
attempt **after** the hook (invisible to it): this is why the cloud
wildcards carry **no** `max_tokens` default and `synthetic/*` is capped at
32768.
The prompt size is **estimated adaptively**: each message part gets a
`chars / token` ratio derived from its symbol density **of its non-digit
characters** — dense code/JSON 2.8 (down to 2.2 at ≥ 35% symbols), prose 4.6,
CJK 1.5, mixed-with-base64 3.6 (linear interpolation in between) — plus
per-message overhead, **tool schemas**, images, and a **fixed +
proportional safety margin** (1024 + 3% of the estimate). Overestimating is
safe (shorter completion), underestimating produces the upstream 400.
Measured on real ~100k-token transcripts `chars / 2.8` alone lands ~1.4–1.8%
below the upstream count and small tool schemas are worth ~80 tokens each —
the old fixed margin lost there and the clamp handed out a `max_tokens` the
upstream refused (2026-10-06 incident, issue #545 text).

**Digits are counted separately** (2026-11-20). `tiktoken cl100k_base` merges
numbers (`2026` = one token) while the llama.cpp pretokenizer splits them:
measured with llama-server `/tokenize` on `small-model`, numeric logs came out
at 2.16 chars/token and JSON with indices at 2.04, i.e. 29% / 15% **more**
tokens than every chars-based estimate. That gap is exactly what pushed a
"compacted" payload ~90k tokens past the context (estimate 214,439, engine
301,397 → upstream 400). The estimate is therefore `digits × 1` + the rest at
its density ratio, and when `tiktoken` (≥ 150k chars) is used it gets
`+ 0.6 × digits`. Re-measured on six calibrated samples (numeric logs, Python
code, base64, prose, JSON, MCP schemas) the estimator now sits **1.03–1.15×**
the engine count instead of 0.71–1.00× — never below it.

**Tool schemas** (the other 2026-10-06 false 413) are counted with
`tiktoken` whenever available (sha1-cached, identical across requests → O(1)
after the first) plus the same digit correction; the density ratio (3.0) is
only the fallback. The older `min(ratio, tiktoken)` kept the estimate from
over-counting the ~100 big MCP schemas of AiderDesk (which the old `chars /
2.2` inflated ~2×: est 126,805 vs 71,796 real) but silently under-counted
numeric **tool results** by ~30% — the tool path was the biggest single hole.
On the opposite side, the old flat `chars / 2.8` over-counted prose
transcripts ~2× (est 171k vs 87.8k real) and triggered the cascade spuriously
— the density ratio fixes that too. If the prompt alone saturates the context
the clamp is useless — there is no room left for the answer — and the
**overflow cascade** below takes over.

Contexts live in `CONTEXT_BY_PREFIX` in `reasoning_clamp.py` and **must stay
aligned with `model_info.max_input_tokens` in `config.yaml` and with the
`--ctx-size` actually passed to the engine** — `small-model` is **65536**
since 2026-12-06 (Q5_K_M quant, mmproj-f16, DFlash draft, q8_0 KV; it ran
81920 and 98304 earlier the same day and 196608 from 2026-11-23 to 2026-12-05, and the
262144 it declared earlier
never loaded: CUDA OOM in the load-time warm-up, 245760 left only
1148 MiB) while `local-model` stays at **196608** — Strata `--context
196608` on the RX 7800 XT, lowered from 262144 on 2026-11-23.
The old 163840 was a stale local cap: the clamp was budgeting 98k tokens less
than the engine really had. **synthetic is
13 explicit entries** (12 chat + the nomic embedding) with the real per-model contexts exposed on `/v1/models`
(`syn:large:text` 524288, `syn:small:text` 196608, `hf:openai/gpt-oss-120b`
131072, …) — litellm's wildcard expansion propagates ids only, never context
fields, so a wildcard cannot expose per-model contexts; a NEW synthetic model
needs a config entry. Wildcards whose upstream does **not** expose
`context_length` in its listing keep a static floor from
`CONTEXT_BY_PREFIX`; for the others their real per-model contexts
(10000–1000000) reach the clamp and the worker
pool dynamically from the provider listings via `_DYN_CTX`/`_window_for` in
`reasoning_clamp.py` but cannot be exposed per-model on `/v1/models`; still
131072 for `groq/openai/gpt-oss-120b` / `-20b`,
whose real Groq context is 131072 even though the `groq/*` wildcard declares
262144 as the ceiling for its largest model; 4096 for `embedding-model` (both
hosts run `--ctx-size 4096` on a **single slot** since 2026-11-25 — the 29
dropped `-np 2` that day, so the per-request ceiling is unchanged from the old
8192/2-slot layout, and the Pi was already `--parallel 1`); 16384 for
`cheap/auto` as the static floor — `llm-router` **does** expose
`context_length` per model, so `cheap/auto` gets its real 16384 from the
listing (and declares it as `model_info.max_input_tokens`); 262144 for `openrouter/*`,
`groq/*`, `gemini/*`, `ollama-cloud/*`). Specific
entries are matched before generic prefixes.

## Context overflow cascade (`B → C → T → T2 → E → T3 → 413`; agentic requests: `D → T3 → 413`)

When `prompt + 1024 + margin > context` the request cannot fit **any** model in
the chain, so shrinking `max_tokens` cannot save it: the prompt itself has to
shrink. `async_pre_call_hook` then runs a cascade and, after each level,
re-estimates the prompt and re-applies the clamp.

**Worker = the request's own model** (user request 2026-10-28, supersedes the
2026-10-06 dynamic pool): every level that makes LLM calls — B compaction,
T/T2 tail summarisation, E map/reduce — calls **the very model the client
asked for** (`_worker_pool(..., only=model)` returns a one-element pool, and
the internal call runs with `fallbacks=[]`). A request for
`synthetic/syn:large:text` is therefore compacted by `synthetic/syn:large:text`,
never by a free/local model behind the scenes. Capacity filters still apply
(the level is skipped when that model cannot hold the body via `_window_for`,
or when it is a non-chat/media model), but the *never-expensive worker* price
filter is bypassed for the request's own model — it is already the model the
client chose. Consequence, intended: if the model is down or too small for the
body, B/T2/E have no safety net — C (BM25, local) remains, then 413.

**Dynamic worker pool (legacy path, wildcard request names only)**
(`_worker_pool` without `only`): a request whose model name is a literal
wildcard (`groq/*`) cannot be called upstream, so those requests fall back to
the old behaviour: every level builds its worker list **dynamically from
`llm_router.model_list`** — every configured model is eligible, wildcards
included. **Dynamic `/v1/models` interrogation** (2026-10-06 request: "adapt
the code to our model list DINAMICALLY"): a background daemon re-reads the
proxy's own `http://127.0.0.1:4000/v1/models` every 10 min (Bearer `master_key`
from the running process, unauth retry on 401, proxy-env bypass — a blocking
self-call inside the event loop would deadlock, so the fetch only lives in
that thread). The listing **adds models missing from `model_list`** to the
worker pool and replaces the static context guesses with the **real
`max_input_tokens`/`max_output_tokens`** (the prompt must fit the real input
cap; the window is `in + out` when both are declared); a model added/removed
in `config.yaml` (or via `/model/new`) is picked up **without code changes or
restarts**. Until the first successful listing the pool behaves exactly as
before (`model_list` + static contexts). `/v1/models` carries no prices, so
cost tiers still come from the gateway listings (below).

**Temporary worker blacklist** (2026-10-06 request: "temp blacklist models
(incrementally) that fail too often when used for
compression/summarization/clamping"): failures are counted **directly at the
worker call sites** (level B compactors, level T/E summarisers — both
exceptions *and* empty answers), not by parsing logs. 3 failures inside a
sliding 10-min window ⇒ blacklisted for **15 min**, and every relapse
**doubles** the ban (capped at 24 h). A clean success consumes a fallover and
decays one strike; a success *while banned* reinstates the model immediately
(provider quota recovered). Blacklisted workers are **demoted to the end of
the pool, never excluded** — if everything else fails they are retried
anyway (self-healing), and the pool never goes empty because of the
blacklist. Client traffic never touches these counters: only internal
compaction/summarisation calls do. **Wildcard expansion**: `model_list` holds patterns (`groq/*`,
`openrouter/*`, …), but an internal call with the literal pattern would send
`model="*"` upstream and 400 — so each pattern is expanded into its
**requestable concrete ids** from the gateway `/models` listing (same source
as the config auto-import; direct upstreams get the prefix added here),
cached 10 min; if a listing is unreachable the pattern itself is kept as a
fallback (tolerant gateways accept it). The fixed lists only set the
*preferred order*; models whose mapped context cannot hold
`chunk + output + margin` are filtered out (so a 240k body is never handed to
a 192k model — note `groq/openai/gpt-oss-120b`/`-20b` are 131072 for real),
non-chat models (`embed`, `whisper`, `guard`, `rerank` substrings) are
excluded, and **every fitting worker** is attempted within a per-level **time
budget** (`WORKER_TIME_BUDGET_S = 420`, checked before each attempt) with
**sticky failover** (the first worker that answers keeps the remaining chunks;
an error or empty answer advances to the next — failures are fast, so the
budget only cuts hung workers). Partial results are kept: some chunks
summarised ⇒ the level succeeds; the level fails — and the cascade moves on —
only when *nothing* was produced. B sizes its compaction
body with the **tiktoken** estimate (not the conservative dense ratio): a
marginal compactor that 400s costs one failover round, while over-filtering
would skip B entirely and drop the request to the lossy C tier.

**Cost-tier ordering** (2026-10-06 request: free models first, then cheap,
then the rest — dynamically): the pool is sorted by **(cost tier,
preference)**, so the preference lists decide only the order *inside* a
tier. **Tier 0 — free**: `openrouter/free`,
`ollama-cloud/*`, any id with the OpenRouter `:free` suffix, any model whose
gateway/brand name contains `free`, models whose gateway `/models` listing
declares a zero price (captured live during wildcard expansion — a provider
listing a new free model is picked up without code changes), and the local
hardware models (`small-model`, `local-model` — own GPU, zero cost).
**Tier 1 — cheap**: first the **listing price** when known — prompt price ≤
`CHEAP_PRICE_USD_PER_TOKEN = 5e-7` (≈ $0.50/M prompt tokens; zero ⇒ tier 0,
hidden/negative prices are ignored) — otherwise **29 name patterns**: `gpt-oss`,
`flash-lite`, `flash`, `lite`, `gemma`, `syn:small`, `small`, `qwen`, `qwq`,
`nano`, `-mini`, `haiku`, `deepseek`, `glm`, `kimi`, `moonshot`, `llama`,
`mistral-small`, `ministral`, `pixtral`, `minimax`, `phi-`, `phi3`, `phi4`,
`nemotron`, `falcon`, `tiny`, `grok-3-mini`, `grok-4-fast` (`-mini` keeps the
dash: `gemini` *contains* the string `mini`, which would classify every Gemini
as cheap; the bare `small` is safe because the local models already matched
tier 0). **Tier 2 — everything else** (gemini-2.5-flash/pro at real listing
prices, paid deepseek/claude/gpt-5 tiers, …), ordered by the level's
preference list. Because the classification is price/brand/pattern based
rather than a closed id list, delisted models drop out via the 10-minute
listing cache and newly listed ones join automatically.

**Never-expensive worker filter** (user directive 2026-10-07: *"NEVER use
expensive models during prompt compression / summarization / clamping"*):
a costly model is not demoted — it is **excluded** from the worker pool
entirely, by a three-layer price engine in `reasoning_clamp.py`:

1. **Our channel's listing price** (authoritative — it is what we actually
   pay): `pricing.prompt` harvested from the gateway listings into
   `_TIER_HINTS`. Price parsing accepts OpenRouter's plain strings and
   Synthetic's `"$0.0000006"` format (previously `float()` silently failed on
   the `$` and Synthetic prices never reached the tiers). Price **beats the
   name**: a free `pro` stays allowed, Kimi-K3 at $3/M is excluded although
   `kimi` is a cheap pattern.
2. **Web price index**: the daemon periodically fetches OpenRouter's
   *public* `api/v1/models` (no key, ~450 models) into `_WEB_PRICES` and
   applies those market prices to **other providers** whose gateways hide
   pricing (groq, gemini), matching by model **family** — the last id
   segment, with date/instruct suffixes normalized
   (`kimi-k2-instruct-0905` → `kimi-k2`).
3. **Flagship regexp net** (`EXPENSIVE_WORKER_RES`) when no price is known:
   `pro`, `opus`, `sonnet`, `ultra`, `premium`, `large`, `max`,
   `kimi-k[3-9]`, `deepseek-v[4-9]`, `gpt-[4-9]`, `o[1-9]`, `grok-[2-9]`,
   `claude`, `command-*` — with a cheap-variant veto
   (`WORKER_CHEAP_OVERRIDE_RES`: `flash`, `mini`, `nano`, `lite`, `small`,
   `tiny`, `haiku`, `fast`, `free`, `air`), so `deepseek-v4-pro` is excluded
   while `deepseek-v4.1-flash`, `o3-mini`, `grok-4-fast`, `claude-3-haiku`
   stay eligible.

A model with **no price signal at all** is also excluded (never gamble
money on an unproven cost). Never excluded: local hardware and free
channels (brand `free`, `:free`, `ollama-cloud`) — zero cost by
definition. `WORKER_MAX_PRICE_USD_PER_TOKEN = CHEAP_PRICE_USD_PER_TOKEN`
(≈ $0.50/M prompt). `openrouter/auto` was removed from `COMPACTOR_MODELS`
for the same reason: auto-routing can land on an expensive model, and the
choice is not controllable.

| Level | What it does | Lossy? |
|---|---|---|
| **B** | Compact the **history** (everything before the last `user` message) with the **request's own model** (2026-10-28), 45 s, no retries, no fallbacks. Legacy wildcard-name requests only: the dynamic pool in cost-tier order, `COMPACTOR_MODELS` first inside a tier. | Faithful summary |
| **C** | `litellm.compression.compress()` — BM25 scoring, low-relevance messages replaced by stubs, system/last-user/last-assistant protected. **Zero LLM calls**, target = 55 % of the context. **Skipped on agentic requests** (body with `tools`/`functions`, or history with `role: tool`, `tool_calls`, `function_call`, or Responses `function_call_output`): on a tool-calling loop the stub is worse than the 413 because the model believes the output is retrievable. Applied only when it actually **settles** the request (`_settled`, measured with the proxy's own estimator — litellm reports on a different scale: 174 197 claimed vs ~261 k estimated); otherwise it is discarded and the cascade continues on the pristine transcript (2026-11-24: on `hybrid-model` C saved only 16 %, T2 then summarised already-stubbed text and E re-summarised the result — pure churn). | **Yes** — the `litellm_content_retrieve` tool is *not* injected and the originals are *not* kept: nothing in this stack serves that tool, so a stub is gone for good. That is why C comes after B, and why the stub's "Use litellm_content_retrieve" sentence is rewritten into an explicit "removed for good" note (`_honest_stubs`) so no client chases a tool that does not exist. |
| **T** | **Split + compress the oversized last `user` message** — the mass often sits in the agent's compiled prompt, which B/C/E keep verbatim. Anchors are preserved verbatim (head 3000 chars / tail 6000 chars, the client's current request lives at the tail) and the middle is chunked (max 8; 90k tokens for cloud workers, up to `COMPACTOR_INPUT_TOKENS` — **163 840** for `local-model`, **49 152** for `small-model`, measured in *estimated tokens* not chars) and summarised by the **request's own model**. A structured note marks the compression. | Yes (middle only) |
| **T2** | **Compress the messages after the last `user` message in place** (tool results, assistant turns) — B/C/E keep the whole tail verbatim and T only touches the last `user` message, so when the mass sits in oversized tool results none of them can help (incident 2026-10-06: 126 640-token tail of which only 842 tokens in the last `user` message). Biggest message first, one at a time, re-estimating after each until the estimate is ≤ **95 % of the context**; only the text `content` is replaced with a summary note — roles, `tool_call_id` and `tool_calls` stay intact so no orphaned tool result 400s. | Yes |
| **E** | Map/reduce over the whole history: ≤ 90k-token chunks (max 8, same local cap as T), each summarised by the **request's own model** (`MAP_TIMEOUT_S = 420 s` each — a 163k-token chunk on the 3060 is ~230 s of prefill + synthesis, measured), partials re-placed before the current request. | Yes |
| **T3** | **Deterministic truncation, no model involved**: keeps head (35 %) and tail of the oversized messages after the last `user` message (and the middle of the last `user` message) and drops the centre, re-estimating after each cut until the estimate is ≤ **95 % of the context**. Last chance before the 413 — it is the only level that *always* gains when T/T2 cannot (short last `user`, compactor down/OOM/quarantined). Incident 2026-11-20 17:23: tail 260 578 tokens, last `user` 536, `small-model` dead → T skipped, T2 `no-gain`, deterministic 413. | Yes (middle of tool results dropped) |
| **D** | **Drop the oldest history blocks** (agentic branch only, 2026-11-24): removes **whole** blocks from the oldest — an `assistant` with `tool_calls` and its `role: tool` results stay in the same block (splitting them produces an orphaned tool result and a provider 400) — keeping the last `AGENT_KEEP_BLOCKS = 6` blocks and the whole tail verbatim, `system`/`developer` never. Then **one** `system` message is inserted after the head system prompts saying which blocks, how many messages and how many tokens are gone and that the rest is verbatim (`D_HEADER`, English: the model reads it). Re-measured with `_estimate_faithful_tokens` after every pass, max 4 passes; the per-block cost used inside a pass is the **incremental** one (`_estimate_block_tokens`: the block's own messages only, *without* the tool/function schemas — counting them per block made D believe 4 blocks had freed 174k tokens when they had freed 6.6k, so it stopped while still over the context and T3 had nothing to truncate: 413 on a 212882-token prompt, 2026-11-25). **No LLM call.** | No — the removed text is gone and the model is *told* it is gone, so it re-reads it with a tool instead of trusting a summary. |
| **F** | Nothing freed space → if the **prompt alone fits** (`est ≤ context`) this is *not* a `prompt_too_large`: `max_tokens` is **forced to the room left** (`context − est − 1024`, flat margin, floor `MIN_FORCED_OUTPUT = 256` — below it the real 413 stands) and the request **is sent**: our 413 was deterministic and killed every client retry, while an upstream 400 is recoverable through the fallback chain and Strata shortens the completion itself (`fit_max_tokens`). Only when the prompt genuinely exceeds the context → **413** with a structured detail (`model`, `context_tokens`, `prompt_tokens_estimated`, `tried`, `hint`). | — |

**Tail-alone shortcut**: B/C/E preserve the tail (last `user` message onward)
verbatim, so if the tail saturates the context *by itself* those levels cannot
help — the cascade tries only T, T2 and T3, then goes straight to F, avoiding
guaranteed useless cloud calls.

**Agentic branch — `D → T3 → 413` only** (incident 2026-11-24, AiderDesk on
`hybrid-model`). On a tool-calling loop the tool results *are* the worker's
verification channel, and B/C/T/T2/E **rewrite** content: T2 replaces the current
turn's tool results with a summary, E summarises the whole history, and the
summariser is the request's own model — on `hybrid` a 12 GB local card. Measured
over 9 identical cascades: history **669 939 chars → a 3 405-char brief**
(0.5 % kept), the same number 8 times out of 9 because the per-chunk cap decides
it. The agent then reports *"I applied the fix but could not verify it — my
tool-output channel is broken in this session"*, or *"the compression proxy is
returning a cached compressed blob … cache collision"*: from inside the session a
summarised tool result is indistinguishable from a broken cache. So
`_is_agentic_request` (body with `tools`/`functions`, or history with
`role: tool`, `tool_calls`, `function_call`, Responses `function_call_output`)
routes `_cascade` to `_cascade_agentic`: **D** first, then **T3** with a floor of
`AGENT_T3_MIN_CHARS = 4000` chars (a 26-line `file_read` result is never cut in
half), then an honest **413** whose `hint` is English and says compaction is the
client's job (`agentic: true`, `prompt_tokens_faithful`, `dropped_blocks`). The
excluded levels show up in `tried` as `skip-agentic`, so the log and the 413 body
say they were left out on purpose, not that they failed.

**Faithful estimate = the agentic threshold** (`_estimate_faithful_tokens`,
2026-11-24): the density-ratio estimator is built to never underestimate — right
when a miss costs a provider 400, disastrous when it costs an agent's history.
Measured on the same AiderDesk request: the cascade fired at **~299 638 estimated
tokens** against the pinned **196 608** context while AiderDesk itself compacts
at **160k** — ~250k tokens of the worker's context destroyed for a request that
fit. The agentic gate therefore uses tiktoken (+ digit correction, **no** `max()`
with the ratio), re-measured after each level; when only the conservative
estimate saturates, the cascade is skipped (`FALSO overflow` in the log) and the
payload is left untouched. Non-agentic requests keep the conservative gate (they
pay for a false 400, not for lost history). The tiktoken pass runs off the event
loop (`asyncio.to_thread`) and only for requests already saturated, so the fast
path is unchanged.

**Language of injected text**: every marker/note that lands in the prompt
(`TAIL_HEADER`, `T2_HEADER`, `T3_HEADER`, `COMPACTED_HEADER`, `D_HEADER`,
`UNRESOLVABLE_IMAGE_NOTE`, `TRUNCATED_STREAM_MARKER`,
`UPSTREAM_NOTICE_STREAM_TEXT`, the agentic 413 hint, the compaction system
prompts) is **English**, because the model reads it and not every model handles
Italian (user preference 2026-11-24). Comments and log lines stay Italian: the
operator reads those.

**Compaction headroom** (`COMPACTION_HEADROOM_PCT = 0.05`, 2026-11-20):
T/T2/T3 stop at `ctx × 0.95`, not at the very edge of the context. Stopping
"just under" is what let the estimator's residual error decide between a 200
and an upstream `400 prompt leaves no room` (measured: T2 estimated 214,439,
the engine counted 301,397). 5 % of a 262k window is ~13k tokens of cushion;
combined with the digit-corrected estimator the compacted payload now lands at
~95 % estimated ≈ ~93 % real.

**Local compactors summarise with reasoning disabled**: `_brief_call` sends
`extra_body={"chat_template_kwargs": {"enable_thinking": false}}` when the
compactor is one of `COMPACTOR_INPUT_TOKENS` (llama.cpp only; verified to pass
through litellm → llama-gate → llama-swap → llama-server). With reasoning on,
a 163k-token chunk spent the whole budget thinking and returned **empty
content** at both `max_tokens` 4096 and 8192 (`finish=length`), so the chunk
was lost on every request; with it off the same chunk returns `finish=stop`
with a 4.5k-char brief in 294 s.

Static per-model contexts: synthetic models are explicit entries in
`config.yaml`, and `CONTEXT_BY_PREFIX` mirrors their real windows exactly
(`syn:large:*` 524 288, `syn:small:text` 196 608, `syn:small:vision` 262 144,
…), matched by exact id before the group floor — the clamp no longer depends
on a completed listing sweep to know a synthetic model's true context.

What is preserved at every level: the **system** messages verbatim, and the
**tail from the last `user` message onward** verbatim (cutting there keeps the
current tool exchanges intact — an orphaned `tool` result would 400).

The cascade runs **only in the async hook** (B, T and E make LLM calls); the
sync `pre_call_hook` applies policy + clamp only. Internal calls are marked with
litellm's own `INTERNAL_CALL_ORIGIN_METADATA_KEY`, which is the recursion
guard (a compaction call must never be compacted again) and keeps them out of
spend logs, rate limits and cooldowns.

## Semantic caching (opt-in)

An optional **semantic cache** (Redis + vector similarity, similar prompts
share a cached answer) is wired into the proxy. It is **OFF by default** and
that default applies to **every** model, so coding agents — which must always
see a fresh answer — are unaffected unless they ask for it. It turns **ON
per-request**, with no extra keys and no second endpoint, only when the client
sends an explicit header:

```
Cache-Control: cache
```

`store` works too. Tokens are matched **exactly** (comma-separated), so
`no-store`/`no-cache` do **not** enable it. The header is translated by
`reasoning_clamp._apply()` into litellm's per-request `cache` flags
(`no-cache` skips the read, `no-store` the write). litellm 1.111 does parse
`Cache-Control` itself, but it only maps `no-cache`/`no-store` into
`data["cache"]` — there is **no** `s-maxage` → `ttl` path for request headers —
so on its own the header could only ever turn caching *off*; the entry TTL is
the configured `ttl: 86400`, not per request.

That assignment is **authoritative**: it replaces whatever `cache` dict litellm
had already built from the header or from key metadata, which means a key-level
`cache: {"no-cache": true}` is not honoured on a request that carries the
enabling header (the per-request decision is taken here, after both).

Two policies for the same proxy, same key:

| Client | Header | Semantic cache |
|---|---|---|
| coding agent / normal chat | *(none)* | **OFF** (default) |
| project with repetitive requests | `Cache-Control: cache` | **ON** |

```bash
# OFF (default) -> a perfectly normal, uncached call
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_KEY" -H "Content-Type: application/json" \
  -d '{"model":"synthetic/syn:small:text","messages":[{"role":"user","content":"hi"}]}'

# ON -> this request reads AND writes the semantic cache
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_KEY" -H "Content-Type: application/json" \
  -H "Cache-Control: cache" \
  -d '{"model":"synthetic/syn:small:text","messages":[{"role":"user","content":"hi"}]}'
```

With the OpenAI SDK, just add the header to the client's default headers.

What the response tells you — measured 2026-12-06 on
`synthetic/syn:small:text`, same prompt every time:

| Request | Result |
|---|---|
| no header | **no** semantic headers at all: not read, not written |
| `Cache-Control: cache` (1st) | miss: `x-litellm-semantic-similarity: 0.0` |
| `Cache-Control: cache` (2nd) | hit: `1.0` + `x-litellm-cache-key: <hash>`, 0.25 s |
| `Cache-Control: cache` + `x-litellm-reasoning-effort: low` | miss (`0.0`): different key |
| the same, repeated | hit (`1.0`) with its own key |
| `Cache-Control: no-store` | no semantic headers: does not enable |

So `x-litellm-semantic-similarity` accompanies **every** enabled request
(`0.0` = miss), `x-litellm-cache-key` only a hit, and a request without the
header has neither.

**What the key contains (and why `reasoning_effort` is part of it).**
`Cache.get_cache_key()` hashes every litellm API parameter
(`ModelParamHelper.get_all_llm_api_params()`: `model`, `reasoning_effort`,
`tools`, `response_format`, `max_tokens`, …); for the semantic cache only
`messages`/`prompt`/`input` are dropped from the scope, so differently worded
prompts can match by vector inside the same bucket. Two consequences:

* `model` is the **group** the client asked for (`model_group` from the routing
  metadata), not the concrete member that served the request;
* `reasoning_effort` is the **normalized** value (see the section above), so
  `xhigh` and `max` share a bucket when both collapse to the same provider
  value, and an answer produced at one effort is **never** served for another
  effort. `metadata.rclamp_effort` is not keyed, which is harmless: the
  deployment hook has already written the concrete value back into
  `reasoning_effort` before the key is computed (`wrapper_async` runs
  `async_pre_call_deployment_hook` and only then `async_get_cache`).

Details / constraints:

- **Backend**: the shared Redis at `/opt/docker/compose/redis` (Redis 8 with
  the `search` module), **DB 0**, index `litellm_semantic_cache`, key prefix
  `litellm_semantic_cache:`, `ttl: 86400`. DB 0 is **mandatory**: RediSearch /
  RedisVL refuses `FT.CREATE` on any `db != 0` and the index is db0-global;
  isolation from other data is by key prefix. The `ttl` is mandatory too — that
  Redis runs with `--maxmemory-policy volatile-lru`, which evicts **only** keys
  that have a TTL.
- **Embedding**: `embedding-model` (Qwen3-Embedding-0.6b, 1024-dim, local via
  `llama-gate`) with **one** fallback, `embedding-model-cheap` on the Orange Pi
  (same model, same 1024-dim space — user request 2026-11-25). A *different*
  embedding model would live in a different vector space and yield false hits,
  which is why the fallback is the same model and nothing else. The pair is
  wired in `router_settings.fallbacks` **and not** in the callback: the cache
  embeds from an internal `aembedding()` call with no per-request kwargs, so
  only the static router list applies there. The whole attempt, fallback hop
  included, must fit `SEMANTIC_CACHE_EMBEDDING_TIMEOUT_SECONDS` **(5 s,
  default, env-only in litellm 1.111)** — which is why the `embedding-model`
  deployment carries **`num_retries: 0`**. Without it the router retried the
  dead primary 3× with backoff/cooldown even though `llama-gate` answers 503 in
  ~0.4 s, and the fallback landed at **~17 s** (measured: one request made 13
  TCP connects to the black-holed `192.168.1.29:11435`), i.e. outside the
  budget = silent cache miss. With 0 retries the chain is **~1.3 s** and the
  semantic path works end-to-end with the PC off (measured: `HTTP 200` with
  1024-dim vectors, and a second identical `Cache-Control: cache` call hitting
  at `x-litellm-semantic-similarity: 1.0` in 1.8 s). `litellm_settings.num_retries: 0`
  is **not** applied to the router in litellm 1.111 (`/router/settings` reports
  3), so the value belongs on the deployment. If both hosts fail — or the prompt
  is long — the cache just misses (fail-open: the request is still served,
  never a wrong answer).
- **Truncation**: the text handed to the embedder is cut to
  `semantic_cache_embedding_max_input_tokens: 2560` — **litellm tokens
  (cl100k)**, not model tokens. Two measured reasons: `embedding-model` sees
  only **4096** tokens of context per request (`--ctx-size 4096` on both hosts
  since 2026-11-25; the 29 used to run `8192` with `-np 2`, which left 4096 to
  a single request — 4001 tokens passed, 4302 got
  `exceeds the available context size (4096 tokens)`. `-np 2` was dropped on
  2026-11-25, so the 29 now runs a single slot like the Pi: the per-request
  ceiling stays **4096**, so no litellm value moves, only concurrent embed
  requests now queue instead of running 2-up — the 5 s budget absorbs that as a
  miss, never as a failed request); and litellm counts with
  tiktoken's cl100k while llama-server uses the Qwen3 tokenizer, which on the
  same text costs 1.00× on prose, 1.13× on Python, 1.38× on UUIDs, 1.55× on
  hex. 2560 × 1.55 ≈ 3968 + BOS stays under 4096. With no explicit value
  litellm would use `model_info.max_input_tokens` (4096) and silently 400 on
  every long prompt. Longer prompts are matched on their prefix; lowering the
  window upstream changes the vector of those long prompts, so entries written
  with the older cut are never matched again and expire with the TTL — no index
  flush required.
- **Scope**: `supported_call_types: [acompletion]` → `/chat/completions` only
  (not embeddings/media). `similarity_threshold: 0.85` is strict: identical or
  near-identical prompts hit, looser paraphrases miss.
- Caching applies only to requests litellm is willing to cache at all (e.g.
  ≤ `max_messages`, default 4 messages).
- To disable semantic caching **entirely**, set `cache: false` in
  `config/config.yaml` (then `sudo systemctl restart docker-compose@litellm`).

## Deployment

```bash
cp config/config.example.yaml config/config.yaml   # then fill in the keys
sudo systemctl restart docker-compose@litellm
```

`docker-compose.yml` expects:
- l'immagine **`litellm-headroom:local`** (build di `Dockerfile.litellm`):
  `docker compose build litellm` prima del primo `up`, oppure lascia che
  `up` la costruisca quando manca. `manage-docker` la ricostruisce da sola
  quando cambia il base image o esce una nuova `headroom-ai` su PyPI;
- **llmtrim non e' piu' richiesto** (disattivato il 2026-11-14): il suo CA
  bundle resta montato SOLO nei gateway (`GW_CA`, che `gw.py` richiede
  all'avvio) e non e' piu' usato da litellm;
- llama-swap on `blastpc` (192.168.1.29, port 11435, **plain HTTP** since
  2026-10-02 — `llama-gate` runs with `GATE_TLS=auto`, so it also works if
  llama-swap goes back to `https` self-signed: it terminates the TLS itself;
  litellm always talks plain HTTP to the gate);
- a `.env` in this directory with `POSTGRES_PASSWORD` (gitignored, created
  once: `printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env`).
  `docker compose up` fails loudly if it is missing.

### PostgreSQL (`litellm-db`)

`litellm` runs with `DATABASE_URL` pointing at the `litellm-db` service
(`postgres:17-alpine`, **no published port**, named volume `litellm_pgdata`).
Without a DB, spend logs have to be disabled (`disable_spend_logs: true`) or
they pile up in RAM; with a DB they are persisted and virtual keys, users,
teams and `/ui` work.

- Migrations: the proxy applies them itself on startup (`run_server` →
  `prisma migrate deploy` + `prisma generate`). The **first** boot with an
  empty DB is slow (minutes, ~224 migrations) — wait for `healthy`, do not
  restart in the middle. `depends_on: litellm-db: service_healthy` keeps the
  proxy from opening its pool against a DB that is not listening yet.
- Tuning is deliberately lightweight (host is an 8GB RPi5):
  `shared_buffers=32MB`, `max_connections=20`, `work_mem=1MB`,
  `maintenance_work_mem=16MB`, `jit=off`, `mem_limit: 192m`. Observed after
  the first migration: ~20-35MB for the DB (the `shared_buffers` 32MB are
  most of it) and ~+15MB in litellm (the prisma query-engine child, 11MB).
  `fsync`/`full_page_writes`/`synchronous_commit` stay at their defaults on
  purpose (host swap is heavily used — durability is not worth the risk).
- `database_connection_pool_limit: 5` in `general_settings`: every Postgres
  connection costs a backend process plus `work_mem`.

**Retention** is done by litellm's own scheduler — no cron, no extra
container, no partitioning. Two independent rules, whichever matches first
deletes the row:

| setting | value | meaning |
| --- | --- | --- |
| `maximum_spend_logs_retention_period` | `30d` | delete rows older than 30 days (job runs every `maximum_spend_logs_retention_interval`, default `1d`) |
| `maximum_spend_logs_size` | `2GB` | hard cap on `LiteLLM_SpendLogs` real size (heap + indexes + TOAST) |
| `maximum_spend_logs_cleanup_target_size` | `1GB` | when the cap is exceeded, delete oldest rows down to this |
| `maximum_spend_logs_size_check_interval` | `1h` | how often the size rule is evaluated (`pg_total_relation_size`) |
| `maximum_spend_logs_cleanup_batch_size` / `_max_batches` | `1000` / `20` | rows per `DELETE`, max statements per run |
| `maximum_spend_logs_cleanup_run_budget` / `_batch_timeout` | `1m` / `30s` | wall-clock budget and per-batch `statement_timeout`, so cleanup never monopolises the small pool |

`store_model_in_db` stays **false**: `config/config.yaml` remains the single
source of truth for models (a UI-created model would bypass the wildcard
expansion and the clamp in `reasoning_clamp.py`).

Backup: `docker exec litellm-db pg_dump -U litellm litellm | gzip > dump.sql.gz`
(the volume survives `docker compose down`, and dies with `down -v`).

> **2026-11-14 — llmtrim disattivato.** Il testo sotto descrive il setup
> *storico* e vale solo se llmtrim viene riacceso. Oggi litellm e i gateway
> escono **diretti** (nessun `HTTPS_PROXY`, nessun `GW_PROXY`, nessun
> `SSL_CERT_FILE`); la compressione del contesto la fa `headroom_callback.py`
> dentro litellm. Con il proxy spento e `HTTPS_PROXY` ancora impostato ogni
> chiamata cloud falliva con `OpenAIException - Connection error` e litellm
> rispondeva 500 su quasi tutti i modelli.

~~All outbound HTTPS traffic from litellm and the gateways goes through
llmtrim (`HTTPS_PROXY`/`GW_PROXY`), so provider calls are intercepted,
tracked and compressed just like direct client traffic. The local model is
in `NO_PROXY` (LAN traffic).~~

### CA trust: mount the **directory**, never the file

`llmtrim` regenerates its MITM CA whenever its interception set widens
(`LLMTRIM_EXTRA_HOSTS`) or the image updates, and `llmtrim-ca-sync` rebuilds
the bundle with `cat … > bundle.tmp && mv` — a **new inode**. A bind-mount of a
**single file** stays pinned to the inode the file had when the container
started, so the replacement is invisible until the container is recreated:
every provider call then fails with
`[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get
local issuer certificate` (aiohttp/httpx wrap it as "Connection error", and
`/v1/models` listings fail the same way).

That is why litellm mounts `…/data/.llmtrim/trust` → `/data/.llmtrim` and the
gateways mount it → `/data/llmtrim` (`GW_CA=/data/llmtrim/ca-bundle.pem`):
a **directory** mount follows file replacements, so a CA rotation is live
without restarting anything. `trust/` contains **only** the public bundle —
`ca.key` (0600) is deliberately outside every container.

### Note on llama-server (local model)

The context reported by `llama-server` is **`--ctx-size / -np`**: `-np 1`, so
`small-model` exposes the whole **65536** (since 2026-12-06: Q5_K_M quant,
mmproj-f16, DFlash draft, q8_0 KV; 81920/98304 earlier the same day, 196608 from
2026-11-23 to 2026-12-05,
229376 before, and the 262144 it declared earlier never loaded — CUDA OOM in
the load-time warm-up — and every compaction call failed, which is what
turned a big prompt into a 413). `local-model` is Strata, `--context 196608` since 2026-11-23 (was
229376, and 262144 before that). The upstream rejects oversized requests with its
own 400 (see **Context clamp** above), consistent with `model_info` in config.
A context flip must be kept in sync in **four** places: llama-swap's `cmd`
(`--ctx-size`) and its `capabilities.context`, `config.yaml` (`model_info`),
`config.example.yaml`, and `CONTEXT_BY_PREFIX` in `reasoning_clamp.py`.
`small-model` is also pinned in `PINNED_CONTEXT` to **65536**, so a stale
llama-gate listing (which still reports 81920/98304 until the engine is restarted)
cannot raise `_window_for` above the declared ceiling during the transition.

**Note on 5-minute client timeouts (AiderDesk and similar AI-SDK clients).**
`Headers Timeout Error` after exactly 5 minutes is **not litellm**: litellm's
per-model timeout for the local model is 1800s. It is the client's HTTP stack
(undici, used by the Vercel AI SDK) whose `headersTimeout` defaults to
300s — the local model can easily take longer than that before the first
response bytes when it is busy or prefilling a huge context. Fix it in the
client (AiderDesk provider settings: set timeout to `false` or > 300000 ms),
not in the proxy.

## Files

```
config/config.yaml        # REAL config (keys) — NOT committed
config/config.example.yaml
docker-compose.yml
reasoning_clamp.py        # litellm callback (reasoning + fallbacks + clamp + overflow cascade)
llama-gate/gate.py
openrouter-gw/gw.py
qwencloud-gw/gw.py        # QwenCloud Token Plan gateway (chat listing rewrite + metadata + filter + cache; media passthrough)
cloudflare-gw/gw.py       # Workers AI gateway (REST listing -> /v1/models, filters, cache)
provider-gw/gw.py         # generic gateway (ID_PREFIX / PATH_PRE / cache)
.env                      # POSTGRES_PASSWORD + UI_USERNAME/UI_PASSWORD — NOT committed
```

## Security

- `config/config.yaml` is in `.gitignore`: it contains real keys. Use
  `config/config.example.yaml` as the template.
- `.env` is in `.gitignore` too: it holds `POSTGRES_PASSWORD` and the proxy UI
  login (`UI_USERNAME` / `UI_PASSWORD`). `docker-compose.yml` only references
  them (`${UI_USERNAME:?...}`), so a missing `.env` fails the boot instead of
  starting the UI without a password.
- No keys are present in the code or the compose file.