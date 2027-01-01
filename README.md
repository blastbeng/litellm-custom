# litellm-custom

A personal LLM router built on **LiteLLM Proxy** with lightweight Python
gateways: a single OpenAI-compatible endpoint (`:4000`) that aggregates local
models (llama-swap on a dedicated PC, plus an always-on cheap stack on an
Orange Pi running llama-swap), cloud providers
(synthetic.new, OpenRouter, Groq, Gemini, Ollama Cloud, Cloudflare Workers AI,
QwenCloud Token Plan), with **dynamic**
wildcard model listing, fallback policy and `reasoning_effort` handling.

```
                     ┌────────────────────────── host (AI PC) ──────────────────────────┐
 client (AiderDesk   │                                                                  │
 / curl / any        │   ┌──────────────────────────────┐                               │
 OpenAI SDK) ────────┼──►│  litellm  :4000              │──────────────► internet       │
 localhost:4000      │   │  + headroom callback         │   diretto     (api.groq.com,   │
                     │   │    (compressione in-process) │               openrouter.ai,     │
                     │   └──┬───┬───┬───────────────────┘               generativelanguage,│
                     │      │   │   │                                   api.synthetic.new,│
                     │      │   │   │                                   token-plan…,     │
                     │      │   │   ├────────────► llama-gate ──► ai-pc:11435          │
                     │      │   │   │      (TCP gate, http|https auto, PC off → 503)      │
                     │      │   │   └────────────► llama-gate-cheap ──► 127.0.0.1       │
                     │      │   │        (TCP gate, plain HTTP, :10001 llama-swap →      │
                     │      │   │         host down → 503)                              │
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
| `llama-gate-cheap` | `llama-gate/gate.py` (same, env-driven) | TCP gate to the **cheap stack** on the Orange Pi Zero 3W (`127.0.0.1:10001`, llama-swap since 2026-12-18 — the old `llm-router` on :10000 is gone) — `GATE_TLS=0` (stdlib `http.server`, plain HTTP, the TLS probe is skipped), `GATE_LABEL` so the 503 names the right host; host down → 503 in ~2s. llama-swap exposes two ids, `auto` and `embedding-model`: litellm exposes `cheap/auto` (explicit `model_name`, one hop to `auto`; the old `cheap/*` wildcard is gone) and `embedding-model-cheap` (explicit entry, one hop to `embedding-model`), while the same listing feeds the per-model real context (`_DYN_CTX`) |
| `openrouter-gw` | `openrouter-gw/gw.py` | OpenRouter listing: path `/v1/*`→`/api/v1/*` + id prefix `openrouter/` |
| `groq-gw`, `gemini-gw` | `provider-gw/gw.py` (generic) | listing with `ID_PREFIX`, `PATH_PRE`, last-good cache |
| `cloudflare-gw` | `cloudflare-gw/gw.py` (dedicated) | Workers AI listing from the REST search endpoint, rewritten as OpenAI `/v1/models`: id prefix `cloudflare/`, property mapping (`context_length`, `pricing`, `reasoning_parameters`), free-plan / deprecated / `-lora` filters, last-good cache |
| `qwencloud-gw` | `qwencloud-gw/gw.py` (dedicated) | QwenCloud Token Plan listing: `*/models`→`/compatible-mode/v1/models`, id prefix `qwencloud/`, static per-model metadata from QwenCloud docs (`context_length`, `max_output_tokens`, `supports_vision`/`supports_video_input`, `reasoning_parameters.efforts`), non-chat filter (image/video/audio/tts/asr/realtime/wan/happywan/decision-model), last-good cache; Authorization forwarded (listing requires the key). Chat/SSE pass through untouched (api_base is already the native path) |
| `reasoning_clamp.py` | litellm callback | `reasoning_effort` policy (no injected default except `moe-model`/`moe-amd-model` → `xhigh`, `x-litellm-reasoning-effort`/`x-reasoning-effort` header wins over the body, per-provider normalization) + fallback policy + semantic-cache opt-in (`Cache-Control`) |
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

| wildcard / route | upstream endpoint | native ids (qwen-moe stack, 2026-12-24) |
|---|---|---|
| `llama-swap/img-*` | `POST /v1/images/generations` | `img-edit-qwen21` (edit calls use `/v1/images/edits`) |
| `llama-swap/vid-*` | `POST /v1/tasks/run` (audio.cpp LatentSync) | `vid-latentsync` |
| `llama-swap/tts-*` | `POST /v1/audio/speech` | `tts-voxcpm2` |
| `llama-swap/music-*` | `POST /v1/audio/speech` | `music-minimax3`, `music-stable-audio`, `music-stable-sfx`, `music-ace-step` |

**qwen-moe-stack caveat:** the current stack also serves unprefixed image ids
`flux-schnell`, `flux-schnell-amd`, `qwen-image`, `krea2` and the ComfyUI video
proxy `comfyui_auto`; those do **not** match the `img-*` / `vid-*` wildcards.
OpenWebUI's image/video connections and `scripts/media/local_short.py` call
llama-swap directly (`/v1`, `/comfyui`, `/v1/tasks/run`), not through litellm.
The `llama-swap/vid-*` wildcard remains declared as `image_generation` for the
legacy sd.cpp video route; `vid-latentsync` is invoked with
`POST /upstream/vid-latentsync/v1/tasks/run` and is not expected to work through
that wildcard. If the unprefixed ids must be exposed via litellm, add explicit
model entries or prefixed ids.

Public name `llama-swap/img-edit-qwen21`; the upstream receives the **native**
id `img-edit-qwen21` (`PatternMatchRouter` capture → `openai/img-edit-qwen21`, then
the `openai` provider strips its own prefix). Same `llama-gate` as the chat
models: PC off → 503 in ~2s, huge model loading → up to 30 min.

- **The `llama-swap/` prefix is mandatory**: `get_known_models_from_wildcard`
  does `split("/", 1)` and expands **nothing** without a `/`.
- **Video is not one endpoint in the current stack**: LTX video goes through
  ComfyUI (`/comfyui/` → `comfyui_auto`), LatentSync through `/v1/tasks/run`
  (`vid-latentsync`). The old sd.cpp `/v1/images/generations` video route
  belonged to the removed `qwen-flash-media-stack-linux`.
- **The chat models of llama-swap keep their unprefixed names**
  (`moe-model`, `moe-amd-model`, `moe-nvidia-model`, `fast-nvidia-model`, `fast-amd-model`, `turbo-nvidia-model`, `turbo-amd-model`, `embedding-model`), with their explicit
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
  (e.g. `tts-voxcpm2` → voices from llama-swap `/v1/audio/voices`).

## Fallback policy

No local model is the universal fallback (user request 2026-10-25).
`fast-nvidia-model` (Ornith 1.5 9B IQ4_XS + DFlash Q4_K_M draft, CUDA0 on the RTX 3060,
65536 context, vision + tools, standalone) is the **local step** of two
chains only: `synthetic/syn:small:text` and `synthetic/syn:small:vision`
(identical chains). `fast-amd-model` (added 2027-01-01) is the same Ornith
1.5 9B IQ4_XS + DFlash Q4_K_M on the RX 7800 XT (Vulkan0, mmproj Q8_0, 32768
context, DFlash n-max 3, vision + tools, standalone, no fallback): it shares
the AMD card with `turbo-amd-model` and excludes `moe-amd-model`.
`turbo-nvidia-model` (Qwen3.5-4B Heretic MTP Q4_K_M imatrix
+ mmproj Q8_0, CUDA0 on the RTX 3060, 32768 context, vision + tools, thinking
off) and `turbo-amd-model` (the same clone on the RX 7800 XT, Vulkan0, ttl
1800, never preloaded) are the latency-first standalone local models; they are
not part of those chains and are invoked directly. When a chain is exhausted, the upstream error
reaches the client unchanged.

Chains (per-request, implemented in `reasoning_clamp.py`):

- **`synthetic/*`** → **no fallback** (user request 2026-10-28). Only the
  exact chains below remain.
- **`synthetic/syn:small:text`** → **`fast-nvidia-model`** → **`openrouter/free`**
  (user request 2026-11-24; `syn:small:vision` has the *identical* chain).
  `fast-nvidia-model` (llama-swap on the PC, behind `llama-gate`, one request at a
  time) comes **first**: it answers when the cloud is out of quota or 429s,
  and 503s in ~2s when the PC is off, so the free cloud step is reached
  immediately. Its real context is 65536. `openrouter/free` is a concrete
  name resolved by the `openrouter/*` wildcard in the model_list.
- **`synthetic/syn:small:vision`** → **`fast-nvidia-model`** → **`openrouter/free`**
  — identical to `syn:small:text`; `fast-nvidia-model` declares
  `supports_vision: true`, so the local step serves vision input too.
- **`synthetic/hf:nomic-ai/nomic-embed-text-v1.5`** → **`embedding-model`**
  (llama-swap: Qwen3-Embedding-0.6b on CPU, context 4096, 1024-dim vectors).
- **`moe-model`** (requested directly) → **no fallback** (standalone local
  llama-swap model, 262144 context).
- **`moe-amd-model`** (requested directly) → **no fallback** (standalone local
  llama-swap model on the AMD GPU only, 49152 context).
- **`moe-nvidia-model`** (requested directly) → **no fallback** (standalone local
  llama-swap model on the RTX 3060 with MoE experts in CPU RAM, 65536 context,
  q4_0 KV, thinking off).
- **`fast-nvidia-model`** (requested directly) → **no fallback** (standalone local
  llama-swap model on the RTX 3060, 65536 context; it is also a *step* of
  the chains above).
- **`fast-amd-model`** (requested directly) → **no fallback** (standalone local
  llama-swap model on the RX 7800 XT via Vulkan, 32768 context).
- **`turbo-nvidia-model`** (requested directly) → **no fallback** (standalone
  local llama-swap model on the RTX 3060, 32768 context, thinking off).
- **`turbo-amd-model`** (requested directly) → **no fallback** (same model on
  the RX 7800 XT via Vulkan, 32768 context, thinking off).
- **`embedding-model`** (requested directly) → **`embedding-model-cheap`**
  (user request 2026-11-25): same model on the Orange Pi, so embeddings keep
  working while the PC is off. Also wired statically in
  `router_settings.fallbacks` for the Redis semantic cache.
- **`cheap/auto`** (Orange Pi llama-swap, called directly) → **no
  fallback**: raw endpoint of the Pi, errors surface to the client unchanged.
- **`llama-swap/*` media models** (`img-*`, `vid-*`, `tts-*`, `music-*`) →
  **no fallback at all** (user request 2026-10-16): a chat model cannot serve
  an image/video/audio request and would 400 upstream.
- **Everything else** (`groq/*`, `gemini/*`, `cloudflare/*`, `qwencloud/*`,
  `openrouter/*`, `openrouter/free`, `ollama-cloud/*`, and any future prefix)
  → **no fallback**.

⚠️ Fallback keys in litellm do **not** support wildcards
(`get_fallback_model_group`: exact match / provider-stripped / `"*"` only),
so the per-model policy is implemented in the `reasoning_clamp.py` callback
via **per-request** `litellm_params.fallbacks`, which override the config
list (`router.py`: `kwargs.get("fallbacks", self.fallbacks)`).
The old catch-all was **removed** (2026-10-25); the
callback sets an explicit `fallbacks` list (often empty) on every request.

### Retry on a transient 400 (`synthetic/syn:large:text`, 2026-12-31)

`syn:large:text` still has **no fallback chain**, but its upstream can answer a
**400** that is really a *network* failure while the provider fetches an
attachment:

```
Error code: 400 - {'error': 'Error from inference backend: 400 HTTP error while
fetching media: error sending request for url (https://…r2.cloudflarestorage.com/…jpg…):
client error (SendRequest): connection error: Connection reset by peer (os error 104)'}
```

Seen on 2026-12-31 09:56 UTC on an AiderDesk request (task `d3967bca`): the
agent loop got the 400, logged `Error during iteration` and abandoned the run.
litellm does **not** retry `BadRequestError` by default (`num_retries: 3` covers
408/409/429/5xx only), and this group has no fallback, so the single transient
failure reached the client.

Fix, scoped to that one model group in `router_settings`:

```yaml
model_group_retry_policy:
  synthetic/syn:large:text:
    BadRequestErrorRetries: 2      # 3 attempts in total
    DefaultRetries: 3              # unchanged behaviour for every other error
```

Measured with a stub endpoint answering 400 on every call: **1 attempt without
the policy, 3 with it** (and `Router.get_num_retries_from_retry_policy` returns
`2` for the group, `None` for any other group, so no other chain is touched).
The same request through the live proxy went from 0.4 s (one attempt) to 9.3 s
(two backoffs of 2 s, three attempts) after the policy was applied.

`config.yaml` is read at proxy start: applying this without a restart goes
through `POST /config/update` with `{"router_settings": {...}}`, which stores a
`router_settings` row in `LiteLLM_Config` **and** applies it to the running
Router (`_add_router_settings_from_db_config` → `Router.apply`). The DB value
disappears from view as soon as the file declares the same key
(`resolve()`: *config wins*), so the file and the DB row carry the same value.

## `reasoning_effort` handling

Rule (2026-12-06, supersedes 2026-12-04 / 2026-11-14; `moe-model` exception
added 2026-12-21, extended to `moe-amd-model`): **nothing is injected by default**.
If the client sends no `reasoning_effort` and no header asks for one, the
parameter is **not sent** and the model's **own** default applies — whatever
the provider picked (`medium`, `high`, or nothing at all). No default lives in
`config.yaml`.

**Exception — `moe-model` and `moe-amd-model`**: they default to **`xhigh`**.
`turbo-nvidia-model` / `turbo-amd-model` run with `--reasoning off` and their
Qwen3.5 chat template has only the boolean `enable_thinking` (no effort
vocabulary): an explicit `reasoning_effort` (`low`/`medium`/`high`/`xhigh`,
body or `x-litellm-reasoning-effort` header) is treated as a request for
thinking and the callback sets `chat_template_kwargs.enable_thinking=true` for
that request (the effort is forwarded too and ignored by the template);
without an effort or with `enable_thinking:false` / effort `none`/`off` the
thinking stays off. **`moe-nvidia-model`** also runs with
`--reasoning off`, but its chat template accepts `low/high/xhigh` when the
request turns thinking on per request (`chat_template_kwargs.enable_thinking:
true`): `reasoning_effort` is forwarded only in that case, and is dropped when
`enable_thinking` is not `true` (sending it without the switch makes
llama-server answer HTTP 500 "Conflicting thinking settings:
enable_thinking=false with reasoning_effort=…"). `medium` is not in the
template vocabulary and clamps down to `low`. This model is **not** in
`DEFAULT_EFFORT_BY_MODEL`: with no header/body effort, nothing is injected and
thinking stays off.
For a direct request to `moe-model` or `moe-amd-model` with no usable effort in
the header or body — including an empty value and the omit keywords below —
`reasoning_clamp` injects `reasoning_effort: "xhigh"`. An explicit real value
(`low`, `high`, …) is still honoured and normalized; `medium` clamps down to
`low` on their `low/high/xhigh` vocabulary. This exception lives in
`reasoning_clamp.py` (`DEFAULT_EFFORT_BY_MODEL`), not in `config.yaml`.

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
**`moe-model` / `moe-amd-model` exception:** these omit keywords are forced to
`xhigh` as well, so they cannot opt out of `xhigh`; send an explicit supported
value such as `low` instead.

Normalization is automatic and **idempotent** (`_normalize_effort`): a value
already in the model vocabulary is kept; `xhigh`/`max` become that model's
**maximum valid** effort; any other value becomes the highest supported value
not above the request (below the floor → the floor); an unknown token is
**dropped** when the vocabulary is authoritative, passed unchanged when the
provider declares none. So a client can always ask `xhigh`: OpenRouter passes
it through, Gemini and Groq receive their `high`, `syn:large:text` keeps it.

**Where it happens** — two passes, both needed:

* `async_pre_call_hook` sees the **public** name the client asked for and
  writes the normalized value back into the body for that provider vocabulary.
* `async_pre_call_deployment_hook` runs **per deployment attempt** — first
  choice, retries and every fallback hop — with `kwargs["model"]` already the
  concrete `litellm_params.model` and `api_base` available. It reads the body
  value, resolves the provider from the deployment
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
| `moe-model`, `moe-amd-model` (local) | `low/high/xhigh` (`EFFORTS_BY_MODEL` + dynamic llama-swap listing) | absent/empty/omit keyword → **`xhigh`**; explicit value normalized |
| `turbo-nvidia-model`, `turbo-amd-model` (local) | `low/medium/high/xhigh` in `EFFORTS_BY_MODEL` | `--reasoning off` upstream + Qwen3.5 template with only `enable_thinking`: an effort **sets `chat_template_kwargs.enable_thinking=true`** for the request and is forwarded (ignored by the template); `none`/`off` or explicit `enable_thinking:false` → effort removed, thinking stays off |
| `moe-nvidia-model` (local) | `low/high/xhigh` (`EFFORTS_BY_MODEL` + dynamic llama-swap listing) | `--reasoning off` upstream: effort forwarded **only** when the body has `chat_template_kwargs.enable_thinking: true` (otherwise removed — avoids the HTTP 500 "Conflicting thinking settings"); `medium` clamps to `low`; no injected default (thinking stays off without an explicit request) |
| everything else (other local models, future prefixes) | not declared | value passed unchanged |

Every decision is logged, except a plain body `keep`/`pass`/`omit`. The
`pre_call_hook` line names the model the client asked for plus the source
(`header=` / `body=`); the deployment-hop line names the **concrete** model of
that attempt and no source (the value comes from the body):

```
[reasoning_clamp] gemini/models/gemini-3-flash-preview: reasoning_effort header=max -> clamp-max high
[reasoning_clamp] synthetic/syn:small:text: reasoning_effort header=xhigh -> clamp-max high
[reasoning_clamp] synthetic/syn:large:text: reasoning_effort header=xhigh -> keep xhigh
[reasoning_clamp] groq/openai/gpt-oss-120b: reasoning_effort header=max -> clamp-max high
[reasoning_clamp] groq/allam-2-7b: reasoning_effort header=high -> drop
[reasoning_clamp] openrouter/free: reasoning_effort header=xhigh -> pass xhigh
[reasoning_clamp] moe-model: reasoning_effort default=xhigh -> pass xhigh
[reasoning_clamp] moe-amd-model: reasoning_effort default=xhigh -> pass xhigh
[reasoning_clamp] openai/syn:small:text: reasoning_effort xhigh -> clamp-max high
```

The last line is the deployment hop (a fallback repairing the value on the
concrete model). A **header** value always logs, even when it is kept;
a body value logs only when the action is not `keep`/`pass`/`omit`; the
`moe-model` / `moe-amd-model` default always logs, including when it overrides
an omit keyword.

Defaults **cannot** live in `litellm_params`: litellm merges those *after*
`async_pre_call_hook`, so a static value would override the normalization (and
the old static `medium` on `openrouter/*` / `ollama-cloud/*` made
`/v1/messages` fail); they were removed from `config.yaml` and
`config.example.yaml`. The only injected defaults (`moe-model`/`moe-amd-model`
→ `xhigh`) live in `reasoning_clamp.py` (`DEFAULT_EFFORT_BY_MODEL`).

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
OpenAI-compatible `*-gw` gateways and llama-swap all answer
`API route not found: '/openai/v1/responses'`. Every hop of the chain died
with that 404, so a request from AiderDesk ended on the last free reserve or
failed outright — the error reported on 2026-12-07.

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
add `"fit_max_tokens": true` to `strata-<model>.json` on the AI PC (or the
About tab → Model settings in its web page; a prompt that leaves no room at
all is still refused). With
`enable_pre_call_checks: false` litellm performs **no** context check at all,
so a big-prompt request kills the **whole fallback chain**
(`synthetic/*` has no fallback since 2026-10-28; 65536 for `fast-nvidia-model` and
`moe-nvidia-model`, 32768 for `fast-amd-model`/`turbo-nvidia-model`/`turbo-amd-model`,
262144 for `moe-model` and 49152 for `moe-amd-model`, 131072 floor
for the synthetic wildcard — real per-model contexts via `_window_for`).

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
measured with llama-server `/tokenize` on the local 9B model, numeric logs came out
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
`--ctx-size` actually passed to the engine** — `fast-nvidia-model` is **65536**
(Ornith-1.5-9B IQ4_XS + DFlash Q4_K_M draft, mmproj BF16, q8_0 KV on the RTX 3060),
`fast-amd-model` is **32768** (same weights on the RX 7800 XT, Vulkan0, mmproj
Q8_0, DFlash n-max 3 — 32768 is what fits next to `turbo-amd-model`),
`turbo-nvidia-model` and `turbo-amd-model` are **32768** (Qwen3.5-4B Heretic
MTP Q4_K_M imatrix, mmproj-Q8_0, q8_0 KV, thinking off; 3060 CUDA / 7800 XT
Vulkan), `moe-nvidia-model` is **65536** (Qwen4-35B-A3B MoE on the RTX 3060
with experts in CPU RAM, Q5_1 n-gram table, q4_0 KV, thinking off),
`moe-model` is **262144** and `moe-amd-model` is **49152** (same Qwen4 MoE on
the RX 7800 XT with `-ncmoe 33`, trimmed to coexist with `turbo-amd-model`).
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
8192/2-slot layout, and the Pi was already `--parallel 1`); 32768 for
`cheap/auto` as the static floor — llama-swap runs `auto` with
`--ctx-size 32768`; `cheap/auto` declares it as `model_info.max_input_tokens`
and gets the real value from the listing when exposed; 262144 for `openrouter/*`,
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
hardware models (`fast-nvidia-model`, `fast-amd-model`, `turbo-nvidia-model`, `turbo-amd-model`, `moe-nvidia-model`, `moe-model`, `moe-amd-model` — own GPU, zero cost).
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
| **C** | `litellm.compression.compress()` — BM25 scoring, low-relevance messages replaced by stubs, system/last-user/last-assistant protected. **Zero LLM calls**, target = 55 % of the context. **Skipped on agentic requests** (body with `tools`/`functions`, or history with `role: tool`, `tool_calls`, `function_call`, or Responses `function_call_output`): on a tool-calling loop the stub is worse than the 413 because the model believes the output is retrievable. Applied only when it actually **settles** the request (`_settled`, measured with the proxy's own estimator — litellm reports on a different scale: 174 197 claimed vs ~261 k estimated); otherwise it is discarded and the cascade continues on the pristine transcript (2026-11-24: on a 12 GB local model C saved only 16 %, T2 then summarised already-stubbed text and E re-summarised the result — pure churn). | **Yes** — the `litellm_content_retrieve` tool is *not* injected and the originals are *not* kept: nothing in this stack serves that tool, so a stub is gone for good. That is why C comes after B, and why the stub's "Use litellm_content_retrieve" sentence is rewritten into an explicit "removed for good" note (`_honest_stubs`) so no client chases a tool that does not exist. |
| **T** | **Split + compress the oversized last `user` message** — the mass often sits in the agent's compiled prompt, which B/C/E keep verbatim. Anchors are preserved verbatim (head 3000 chars / tail 6000 chars, the client's current request lives at the tail) and the middle is chunked (max 8; 90k tokens for cloud workers, up to `COMPACTOR_INPUT_TOKENS` — **163 840** for `moe-model`, **36 864** for `moe-amd-model`, **49 152** for `fast-nvidia-model`, **32 768** for `moe-nvidia-model`, **20 480** for `fast-amd-model` / `turbo-nvidia-model` / `turbo-amd-model`, measured in *estimated tokens* not chars) and summarised by the **request's own model**. A structured note marks the compression. | Yes (middle only) |
| **T2** | **Compress the messages after the last `user` message in place** (tool results, assistant turns) — B/C/E keep the whole tail verbatim and T only touches the last `user` message, so when the mass sits in oversized tool results none of them can help (incident 2026-10-06: 126 640-token tail of which only 842 tokens in the last `user` message). Biggest message first, one at a time, re-estimating after each until the estimate is ≤ **95 % of the context**; only the text `content` is replaced with a summary note — roles, `tool_call_id` and `tool_calls` stay intact so no orphaned tool result 400s. | Yes |
| **E** | Map/reduce over the whole history: ≤ 90k-token chunks (max 8, same local cap as T), each summarised by the **request's own model** (`MAP_TIMEOUT_S = 420 s` each — a 163k-token chunk on the 3060 is ~230 s of prefill + synthesis, measured), partials re-placed before the current request. | Yes |
| **T3** | **Deterministic truncation, no model involved**: keeps head (35 %) and tail of the oversized messages after the last `user` message (and the middle of the last `user` message) and drops the centre, re-estimating after each cut until the estimate is ≤ **95 % of the context**. Last chance before the 413 — it is the only level that *always* gains when T/T2 cannot (short last `user`, compactor down/OOM/quarantined). Incident 2026-11-20 17:23: tail 260 578 tokens, last `user` 536, local worker dead → T skipped, T2 `no-gain`, deterministic 413. | Yes (middle of tool results dropped) |
| **D** | **Drop the oldest history blocks** (agentic branch only, 2026-11-24): removes **whole** blocks from the oldest — an `assistant` with `tool_calls` and its `role: tool` results stay in the same block (splitting them produces an orphaned tool result and a provider 400) — keeping the last `AGENT_KEEP_BLOCKS = 6` blocks and the whole tail verbatim, `system`/`developer` never. Then **one** `system` message is inserted after the head system prompts saying which blocks, how many messages and how many tokens are gone and that the rest is verbatim (`D_HEADER`, English: the model reads it). Re-measured with `_estimate_faithful_tokens` after every pass, max 4 passes; the per-block cost used inside a pass is the **incremental** one (`_estimate_block_tokens`: the block's own messages only, *without* the tool/function schemas — counting them per block made D believe 4 blocks had freed 174k tokens when they had freed 6.6k, so it stopped while still over the context and T3 had nothing to truncate: 413 on a 212882-token prompt, 2026-11-25). **No LLM call.** | No — the removed text is gone and the model is *told* it is gone, so it re-reads it with a tool instead of trusting a summary. |
| **F** | Nothing freed space → if the **prompt alone fits** (`est ≤ context`) this is *not* a `prompt_too_large`: `max_tokens` is **forced to the room left** (`context − est − 1024`, flat margin, floor `MIN_FORCED_OUTPUT = 256` — below it the real 413 stands) and the request **is sent**: our 413 was deterministic and killed every client retry, while an upstream 400 is recoverable through the fallback chain and Strata shortens the completion itself (`fit_max_tokens`). Only when the prompt genuinely exceeds the context → **413** with a structured detail (`model`, `context_tokens`, `prompt_tokens_estimated`, `tried`, `hint`). | — |

**Tail-alone shortcut**: B/C/E preserve the tail (last `user` message onward)
verbatim, so if the tail saturates the context *by itself* those levels cannot
help — the cascade tries only T, T2 and T3, then goes straight to F, avoiding
guaranteed useless cloud calls.

**Agentic branch — `D → T3 → 413` only** (incident 2026-11-24, AiderDesk). On a tool-calling loop the tool results *are* the worker's
verification channel, and B/C/T/T2/E **rewrite** content: T2 replaces the current
turn's tool results with a summary, E summarises the whole history, and the
summariser is the request's own model — on a 12 GB local card. Measured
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
  effort. The deployment hook has already written the concrete value back into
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
  TCP connects to the black-holed `127.0.0.1:11435`), i.e. outside the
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
- llama-swap on the AI PC (127.0.0.1, port 11435, **plain HTTP** since
  2026-10-02 — `llama-gate` runs with `GATE_TLS=auto`, so it also works if
  llama-swap goes back to `https` self-signed: it terminates the TLS itself;
  litellm always talks plain HTTP to the gate);
- a `.env` in this directory (gitignored) with `POSTGRES_PASSWORD`,
  `UI_USERNAME`, `UI_PASSWORD`, and the LAN addresses used by the gates:
  `AI_PC_HOST` (llama-swap host) and `OPENWEBUI_HOST` (cheap-stack host).
  Create the password once with
  `printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env` and fill
  the rest by hand.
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

### Note on llama-server (local models)

The context reported by `llama-server` is **`--ctx-size / -np`**: `-np 1`, so
`fast-nvidia-model` exposes the whole **65536** (Ornith-1.5-9B IQ4_XS + DFlash
Q4_K_M draft, mmproj BF16, q8_0 KV, CUDA0 on the RTX 3060), `fast-amd-model`
exposes **32768** (same Ornith on the RX 7800 XT, mmproj Q8_0, DFlash n-max 3)
and
`turbo-nvidia-model` / `turbo-amd-model` expose **32768** (Qwen3.5-4B Heretic
MTP Q4_K_M imatrix, mmproj-Q8_0, q8_0 KV, `--reasoning off`; CUDA0 on the RTX
3060 / Vulkan0 on the RX 7800 XT). `moe-nvidia-model` also exposes
**65536** (Qwen4-35B-A3B MoE on the RTX 3060 with experts in CPU RAM,
Q5_1 n-gram table, `--reasoning off`, no MTP; tuned to `-ncmoe 18 -t 8` on
Linux and `-ncmoe 17 -t 12` on Windows, q4_0 KV, ubatch 2048) and accepts `reasoning_effort` `low`/`high`/`xhigh`
only when the request sets `chat_template_kwargs.enable_thinking=true`
(otherwise the effort is dropped — see `reasoning_effort` handling).
`moe-model` and `moe-amd-model` (Qwen4-35B-A3B MoE,
llama-server; the latter pinned to the RX 7800 XT only) expose **262144**,
support `reasoning_effort` `low`/`high`/`xhigh` and default to `xhigh` in
`reasoning_clamp.py`. The upstream rejects oversized requests with its
own 400 (see **Context clamp** above), consistent with `model_info` in config.
A context flip must be kept in sync in **four** places: llama-swap's `cmd`
(`--ctx-size`) and its `capabilities.context`, `config.yaml` (`model_info`),
`config.example.yaml`, and `CONTEXT_BY_PREFIX` in `reasoning_clamp.py`.
`fast-nvidia-model` is also pinned in `PINNED_CONTEXT` to **65536**, and
`turbo-nvidia-model` / `turbo-amd-model` to **65536** and `moe-nvidia-model`
to **65536**, so a stale llama-gate listing cannot raise `_window_for` above
the declared ceiling.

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
qwencloud-gw/gw.py        # QwenCloud Token Plan gateway (listing rewrite + metadata + chat filter + cache)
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