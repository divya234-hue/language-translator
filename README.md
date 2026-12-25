# AI Language Translator

[![CI](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml/badge.svg)](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml)

A full-stack translation web app. A FastAPI backend serves Helsinki-NLP MarianMT models locally, converted to CTranslate2 int8, so there is no third-party translation API and no API key. PyTorch is needed only to convert the models, not to run the app. A React + TypeScript frontend calls it over REST.

![Screenshot of the translator UI](docs/screenshot.png)

> **Live demo:** _placeholder — no public deployment yet._

## Features

- Translation between English, French, German, Spanish and Hindi. Any two different languages can be paired. Pairs without English (for example Hindi → French) are translated through English (hi → en → fr).
- The backend is the single source of truth for languages and the text limit (`GET /api/languages`). The UI loads both from it and shows loading and error states.
- Long text is split into sentences and translated in batches. Paragraph breaks are kept and nothing is truncated. Pieces with no letters or digits in any script (".", "?!", emoji) are copied through unchanged without calling the model. `।` and `॥` end Hindi sentences. Common abbreviations (Dr., Mr., Mrs., Ms., Prof., e.g., i.e.) and decimals such as 3.5 do not.
- Inference sits behind a small engine interface (`app/services/engines.py`). The default engine is CTranslate2 int8; `INFERENCE_ENGINE=pytorch` selects the original PyTorch models. Routing, pivoting, splitting, caching, locking and error handling are the same for both.
- One command (`python -m app.convert_models`) converts the 8 pinned models to int8. It is safe to rerun and to interrupt, and it never runs inside a request. Each model's `model.bin` SHA-256 is checked again every time the app loads it.
- `PRELOAD_MODELS` loads chosen models at startup, so there is no slow first request. `/ready` stays 503 until they have loaded.
- Model loading and inference run in a worker thread, so a translation never blocks other requests such as `/health`. Each model loads only once, even under simultaneous first requests.
- Thread-safe in-memory LRU + TTL translation cache behind a small interface.
- Per-client rate limit on `POST /api/translate` (429 with `Retry-After`).
- JSON logs with request ID, language pair, latency and cache hit/miss. The user's text is never logged.
- `/health` (liveness) and `/ready` (readiness) endpoints.
- UI: language swap, copy to clipboard, text-to-speech playback, character counter, and a translation history kept in `localStorage`.
- Docker images for both services, a one-time model conversion service, and a `docker-compose.yml` that starts them together. An optional image with the models built in runs as a single container.

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|static files| N[nginx<br/>frontend container]
    U -->|REST: fetch| R

    subgraph B[FastAPI backend]
        direction TB
        M[Middleware<br/>CORS, request ID, JSON logs] --> R[Routes<br/>/api/languages, /api/translate,<br/>/health, /ready]
        R -->|rate limit| T[Translator service]
        T --> S[Sentence splitter]
        T --> C[(LRU + TTL cache)]
        T -->|worker thread| E[Inference engine<br/>CTranslate2 int8 or PyTorch]
    end

    E -->|read-only| MV[(Converted int8 models<br/>MODELS_DIR)]
    HF[(Hugging Face<br/>pinned revisions)] --> CV[convert_models<br/>one-time job, needs torch]
    CV -->|writes, manifest last| MV
```

| Layer | Location | Responsibility |
|---|---|---|
| Routes | `backend/app/routes/` | HTTP endpoints, rate limiting, mapping domain errors to status codes |
| Models | `backend/app/models/` | Pydantic request and response schemas, text validation |
| Services | `backend/app/services/` | Languages and routes, sentence splitting, cache, model loading (`translator.py`), inference engines (`engines.py`), converted-model checks (`model_store.py`) |
| Conversion | `backend/app/convert_models.py` | Converts the pinned models to CTranslate2 int8; run once, never by a request |
| Exceptions | `backend/app/exceptions.py` | Domain errors raised by services. Services never import `HTTPException` |
| Frontend | `frontend/src/` | React components, `useLanguages` hook, API client, history storage |

## Tech stack

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Vitest, React Testing Library
- **Backend:** Python 3.12, FastAPI, Pydantic, pydantic-settings, uvicorn
- **Machine learning:** CTranslate2 (int8 inference), Hugging Face Transformers (only the tokenizer at runtime), PyTorch (conversion, evaluation and the optional PyTorch engine), MarianMT models from Helsinki-NLP
- **Tooling:** pytest, pytest-cov, ruff, ESLint, uv (lock files), pip-audit, npm audit, GitHub Actions, Docker, nginx

## Local setup (Windows PowerShell)

### Backend

Requires Python 3.12. The lock files are generated for 3.12, which matches the Docker image.

```powershell
cd backend
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt     # tests, plus torch for converting the models
python -m app.convert_models            # once: converts the 8 models into backend\models
uvicorn app.main:app --reload --port 8000
```

- **Lock files:** all four `requirements*.txt` files are hash-pinned (see [Updating dependencies](#updating-dependencies)). `requirements.txt` is enough to *serve* and contains no torch. Converting needs torch, from `requirements-convert.txt` or `requirements-dev.txt`, which pull CPU-only PyTorch from `https://download.pytorch.org/whl/cpu`.
- **Converting:** the command downloads each model from its pinned Hugging Face revision (safetensors only) into `%USERPROFILE%\.cache\huggingface`, converts it to int8 (72–76 MB each) and writes it to `backend\models`, which is git-ignored. Models that are already converted and verified are skipped, so rerunning is safe. Use `--force` to convert again.
- **Safe to interrupt:** each model is built in a temporary folder, test-translated, and given its `manifest.json` (revision, quantization, SHA-256 of `model.bin`) as the last file. Only then is the folder renamed into place. Leftover temporary folders are deleted on the next run.
- **Missing models:** if a converted model is missing, `/ready` is 503 and lists `converted model missing for <pair>: run python -m app.convert_models`. Requests that need that model return 503, and the log names the pair and the reason.
- **Expected message:** without torch, Transformers prints `PyTorch was not found...` at startup. The app only uses its tokenizer, which does not need torch.
- API docs: Swagger UI at http://localhost:8000/docs, ReDoc at http://localhost:8000/redoc.

### Frontend

```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173
```

### Configuration files

Optional: copy `backend\.env.example` to `backend\.env` and `frontend\.env.example` to `frontend\.env` to change settings (see [Configuration](#configuration)).

## Docker

Docker Desktop with Compose v2 is required. From the repository root:

```powershell
docker compose up --build -d
docker compose ps
```

- **Frontend:** http://localhost:8080
- **Backend:** http://localhost:8000

If those host ports are taken, choose others. The CORS origin and the frontend's API URL follow automatically:

```powershell
$env:BACKEND_PORT = "8081"; $env:FRONTEND_PORT = "8090"
docker compose up --build -d
```

### Services and images

The backend Dockerfile has three targets. Compose uses `convert` and `runtime`.

- **`convert` (one-time job):**
  - Image `language-translator-convert`, 1.99 GB on disk (431 MB compressed), because it contains torch.
  - Runs `python -m app.convert_models` and exits. It writes the int8 models to the `models` volume and downloads through the `hf-cache` volume.
  - Models that are already converted and verified are skipped, so later starts take seconds.
  - **If it fails:** `docker compose up` stops with `service "convert" didn't complete successfully: exit 1` and exit code 1. The backend is never started. The convert log names each pair that failed and why.
- **`runtime` (backend):**
  - Image `language-translator-backend`, 695 MB on disk (159 MB compressed), with no torch. The Phase 4 PyTorch image was 1.87 GB (402 MB).
  - Mounts the `models` volume read-only and sets `HF_HUB_OFFLINE=1`, so it never downloads anything.
  - Compose sets `PRELOAD_MODELS=all`.
  - Runs as a non-root user (`app`, uid 10001).
  - Its healthcheck calls `/ready` with a 120 s start period (all 8 models loaded in 4.2–11.8 s here) and a 2 s start interval. A slow preload therefore never marks it unhealthy, and it becomes healthy as soon as it is ready.
- **`baked` (optional, single container):** the runtime image with the int8 models copied in, for hosts without compose or volumes. See below.
- **Frontend:**
  - A multi-stage build: Node builds the Vite bundle, then `nginx-unprivileged` serves it on port 8080 as a non-root user.
  - `VITE_API_URL` is a build argument, because Vite inlines it at build time.

All containers run with a read-only root filesystem, all Linux capabilities dropped and `no-new-privileges`. The frontend starts only after the backend is healthy.

### Volumes

- **`models`:** the converted int8 models, mounted at `/models` (`MODELS_DIR`). It is writable by the convert job and read-only for the backend.
- **`hf-cache`:** the Hugging Face downloads used by the convert job, mounted at `/data/huggingface` (`HF_HOME`). A volume left from an earlier PyTorch setup is reused, so nothing is downloaded again.
- **Restarts:** both volumes survive `docker compose down`, `up` and rebuilds. After a restart the convert job skips all 8 models, even with `HF_HUB_OFFLINE=1`.
- **Offline:** `$env:HF_HUB_OFFLINE = "1"; docker compose up -d` converts only from what is already in `hf-cache`.
- **Deleting the models:** `docker compose down -v` deletes both volumes.

### Single container with the models built in

```powershell
docker build --target baked -t language-translator-backend:baked backend
docker run -d -p 8000:8000 -e CORS_ORIGINS=http://localhost:8080 language-translator-backend:baked
```

- **Build:** the build downloads and converts the models, so it needs network access. The image is 1.88 GB on disk (692 MB compressed). The downloads go to a BuildKit cache mount, so they are not in the image, and a build that fails part-way reuses them on the next attempt.
- **Run:** the container needs no volume and no network (`HF_HUB_OFFLINE=1` is set in the image), and it preloads all models (`PRELOAD_MODELS=all`).

### Stopping

```powershell
docker compose down
```

## API

All responses are JSON.

- **Request ID:** every response carries an `X-Request-ID` header. A client may send its own `X-Request-ID`, and the server reuses it if it is well-formed; otherwise the server generates one. The same ID appears in the server's logs.
- **Error format:** errors return `{"detail": ...}`. `detail` is a string, except on 422, where it is a list of `{loc, msg, type}` objects.

### `GET /api/languages`

```json
{
  "languages": [
    {"code": "en", "name": "English"},
    {"code": "fr", "name": "French"},
    {"code": "de", "name": "German"},
    {"code": "es", "name": "Spanish"},
    {"code": "hi", "name": "Hindi"}
  ],
  "max_text_length": 1000
}
```

### `POST /api/translate`

Request:

```json
{"text": "Hello, how are you?", "source_language": "en", "target_language": "fr"}
```

Response `200`:

```json
{"translated_text": "Bonjour, comment allez-vous ?", "source_language": "en", "target_language": "fr"}
```

| Status | When |
|---|---|
| 400 | Unsupported language, or source and target are the same |
| 422 | Invalid body: empty text, or text longer than `MAX_TEXT_LENGTH` |
| 429 | Rate limit exceeded. The `Retry-After` header gives the seconds to wait |
| 500 | Inference failed |
| 503 | A model could not be loaded, or the runtime is incompatible |

Error responses contain a generic message only. Exception types and tracebacks go to the server log, never to the client.

### `GET /health`

Liveness. Returns `200 {"status": "ok", ...}` whenever the process is serving HTTP. It checks nothing else.

### `GET /ready`

Readiness: whether this instance may receive translation traffic.

- **When it returns 200:** all of the following hold, and the response is `{"status": "ready", "engine": "ctranslate2", "device": "cpu", "loaded_models": [...]}`.
  - Startup has finished.
  - The runtime checks have passed: the engine's library is installed (and for PyTorch, torch ≥ 2.6), and the configured device is usable.
  - With CTranslate2, **all 8** converted models are present.
  - Every model in `PRELOAD_MODELS` has loaded.
  - The app is not shutting down.
- **Models not preloaded:** they load on their first request. `loaded_models` shows which ones are in memory.
- **When it returns 503:** the response is `{"status": "not_ready", "reasons": [...]}`. Possible reasons:
  - `converted model missing for en-fr: run python -m app.convert_models`
  - `loading models: en-fr, hi-en`
  - `model failed to load: hi-en`
- **A failed preload:** the response names only the pair. The exception type and traceback go to the server log. The process keeps running, and the other models still serve.

## Configuration

### Backend settings

The backend reads these environment variables, or `backend\.env`, through pydantic-settings. `backend\.env.example` lists exactly these keys, and a test fails if the two disagree.

| Variable | Default | Meaning |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated browser origins allowed to call the API |
| `INFERENCE_ENGINE` | `ctranslate2` | `ctranslate2` (int8 models from `MODELS_DIR`) or `pytorch` (needs torch from `requirements-convert.txt`) |
| `MODELS_DIR` | `backend/models` | Where the converted int8 models are stored |
| `INFERENCE_THREADS` | `4` | CPU threads per translation (`0` = the library's default) |
| `MAX_CONCURRENT_TRANSLATIONS` | `2` | Translations running model code at the same time. See [Concurrency](#concurrency) before changing it or `INFERENCE_THREADS` |
| `PRELOAD_MODELS` | `none` | `none`, `all`, or pairs such as `en-fr,hi-en` to load at startup |
| `MODEL_DEVICE` | `auto` | `auto` (CUDA if it is usable, else CPU), `cpu` or `cuda`. With CTranslate2, "usable" means the CUDA 12 cuBLAS library loads, not only that a GPU exists |
| `MAX_TEXT_LENGTH` | `1000` | Maximum characters per request. The frontend reads it from `/api/languages` |
| `CACHE_MAX_ENTRIES` | `500` | Translation cache size (`0` disables the cache) |
| `CACHE_TTL_SECONDS` | `3600` | Lifetime of a cache entry |
| `RATE_LIMIT_ENABLED` | `true` | Turn the rate limit on or off |
| `RATE_LIMIT_REQUESTS` | `30` | Requests allowed per client per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Length of the sliding window |

### Frontend settings

| Variable | Default | Meaning |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000` | Backend base URL. Read at build time, so rebuild after changing it |

### Docker Compose settings

| Variable | Default | Meaning |
|---|---|---|
| `BACKEND_PORT` | `8000` | Host port for the backend |
| `FRONTEND_PORT` | `8080` | Host port for the frontend |
| `CORS_ORIGINS` | `http://localhost:${FRONTEND_PORT}` | Passed to the backend |
| `PRELOAD_MODELS` | `all` | Passed to the backend |
| `HF_HUB_OFFLINE` | `0` | For the convert job: `1` = convert only from the `hf-cache` volume, never download. The backend never downloads |

## Testing

### Backend

```powershell
cd backend
.\venv\Scripts\Activate.ps1
ruff check .
ruff format --check .
pytest --cov --cov-report=term-missing
```

- **Mocked engine:** the test suite replaces the inference engine with a fake. It patches `ctranslate2.Translator` and the Transformers loaders so they fail, and it points `MODELS_DIR` at an empty temporary folder. It needs no network and no model files. Conversion tests mock the download and the converter.
- **Coverage:** must stay at or above 95% (`fail_under` in `pyproject.toml`).

Opt-in real-model tests (en→fr, hi→fr and a two-paragraph input, using the converted models):

```powershell
python -m app.convert_models
$env:RUN_SLOW_TESTS = "1"; pytest -m slow -s; Remove-Item Env:RUN_SLOW_TESTS
```

### Frontend

```powershell
cd frontend
npm run lint
npm test
npm run build
```

### Continuous integration

`.github/workflows/ci.yml` runs on pull requests and on pushes to `main`. It has four jobs:

- **Backend:** checks that the Python version matches the Dockerfile, installs from `requirements-dev.txt`, then runs ruff (lint and format check) and pytest with coverage.
- **Backend runtime:** installs only `requirements.txt`. It checks that torch is not installed, and that the app imports and selects CTranslate2 without it.
- **Frontend:** `npm ci`, ESLint, Vitest and the production build.
- **Dependency audit:** `pip-audit` on all four lock files (and torch under its PyPI version), and `npm audit`. This job is non-blocking, so a newly published advisory does not block unrelated merges.

No job downloads a model.

## Model evaluation

`backend/evaluation/` measures translation quality and speed for all 20 language pairs: 8 direct, and 12 pivoted through English.

- **What it runs:** the app's own translation path (`translate_text`: splitting, chunking, batching, pivoting). The translation cache is off, and the HTTP layer with its rate limit is not involved.
- **What it compares:**
  - **PyTorch fp32:** the app's PyTorch engine (`INFERENCE_ENGINE=pytorch`), which the app served before it switched to CTranslate2.
  - **CTranslate2 int8:** the same pinned models, converted with the app's own converter. This is what the app serves now.
  - Both run through the app's engine interface; only the engine differs.
- **Fair comparison:** both engines use the same sentences, beam size (each model's own setting: 4, and 6 for hi-en), batch size, CPU thread count and warm-up. Runs happen one at a time, each in its own process.
- **What it measures:**
  - quality (spBLEU, chrF)
  - latency per sentence (p50, p95)
  - size of the weight files
  - peak memory of the process
- **Metrics:**
  - **spBLEU:** BLEU computed with sacrebleu's `flores200` SentencePiece tokenizer, the same tokenizer for every language. sacrebleu's default `13a` tokenizer only splits on ASCII punctuation, so it would leave Hindi's `।` attached to the word before it.
  - **chrF:** reported next to spBLEU. It is computed on characters and needs no tokenizer.
  - **Not comparable with model cards:** spBLEU is a different metric from the 13a BLEU on the OPUS-MT model cards, so the numbers must not be compared with those.

### Results

The evaluation was run on 2026-12-24 (full devtest, 1012 sentences per pair), before Phase 6 of this project. At that time the app served the PyTorch models. Since Phase 6 the app serves the CTranslate2 int8 engine measured here. The served models are byte-identical to the evaluated ones, and translating the first 50 sentences of each direct pair through the app reproduces the saved int8 outputs exactly (400/400). See [Serving measurements](#serving-measurements).

#### Key findings

All numbers come from `backend/evaluation/results/flores200-devtest.json`.

- **Setup:** one laptop, CPU only (AMD Ryzen 7 170, 8 cores / 16 threads, 15.3 GB RAM, Windows 11), 8 threads, run one engine at a time. The laptop was in light use during the run (CPU 4.2% busy just before it started), so the latencies may include some interference.
- **Speed:** CTranslate2 int8 was **6.65× faster** per sentence: the median over the 20 pairs of the PyTorch p50 / int8 p50 ratio. The range was 5.73× to 9.40×.
- **Size:** the 8 direct models' weights total **2318.8 MB** for PyTorch fp32 and **591.6 MB** for int8, 3.9× smaller.
- **Quality, 8 direct models:** mean spBLEU is **35.32** (PyTorch) and **35.09** (int8), a difference of −0.23. Mean chrF is 57.76 and 57.52.
- **Significance:** in **3 of the 20 pairs** the 95% interval for the spBLEU difference excludes 0: en-hi −0.61, fr-de −0.38 and de-en −0.33, all slightly worse with int8. For chrF it is 5 of 20 (en-hi, de-en, es-en, hi-en, fr-hi). In the other pairs, no difference was measurable.
- **Weakest direction:** translation **into Hindi** scores lowest. With int8, the 4 pairs into Hindi average 11.61 spBLEU (9.58–13.85), the 4 pairs out of Hindi average 16.04, and the 12 pairs without Hindi average 36.40. en-hi (13.85) is the weakest direct model.

<!-- EVAL-RESULTS:START -->
| Pair | Type | Engine | spBLEU | chrF | p50 ms | p95 ms | Weights MB | Peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| en-fr | direct | PyTorch fp32 | 52.9 | 69.8 | 1257.8 | 2118.8 | 286.9 | 861.4 |
| en-fr | direct | CTranslate2 int8 | 52.7 | 69.7 | 168.4 | 290.9 | 73.2 | 461.1 |
| en-de | direct | PyTorch fp32 | 42.9 | 63.5 | 1074.9 | 1853.8 | 284.1 | 869.5 |
| en-de | direct | CTranslate2 int8 | 42.6 | 63.4 | 170.4 | 292.1 | 72.5 | 461.1 |
| en-es | direct | PyTorch fp32 | 31.3 | 55.1 | 1246.9 | 2127.4 | 297.6 | 817.9 |
| en-es | direct | CTranslate2 int8 | 31.2 | 55.1 | 159.9 | 270.8 | 75.9 | 466.8 |
| en-hi | direct | PyTorch fp32 | 14.5 | 36.0 | 1104.7 | 1923.7 | 291.6 | 869.4 |
| en-hi | direct | CTranslate2 int8 | 13.8 | 35.1 | 145.3 | 262.6 | 74.4 | 467.1 |
| fr-en | direct | PyTorch fp32 | 45.9 | 66.9 | 1159.9 | 2131.0 | 286.9 | 816.8 |
| fr-en | direct | CTranslate2 int8 | 45.8 | 66.8 | 202.3 | 336.1 | 73.2 | 463.5 |
| de-en | direct | PyTorch fp32 | 44.3 | 66.1 | 1349.1 | 2310.8 | 284.1 | 783.1 |
| de-en | direct | CTranslate2 int8 | 43.9 | 65.9 | 143.5 | 257.0 | 72.5 | 462.1 |
| es-en | direct | PyTorch fp32 | 32.2 | 58.4 | 1285.6 | 2388.7 | 297.6 | 799.1 |
| es-en | direct | CTranslate2 int8 | 32.1 | 58.2 | 184.2 | 340.1 | 75.9 | 465.3 |
| hi-en | direct | PyTorch fp32 | 18.7 | 46.2 | 1478.8 | 2700.4 | 290.0 | 857.0 |
| hi-en | direct | CTranslate2 int8 | 18.6 | 46.0 | 214.8 | 373.2 | 74.0 | 472.5 |
| fr-de | pivot (fr-en → en-de) | PyTorch fp32 | 33.7 | 56.8 | 2632.7 | 4575.1 | 571.0 | 1180.4 |
| fr-de | pivot (fr-en → en-de) | CTranslate2 int8 | 33.3 | 56.6 | 426.2 | 712.2 | 145.6 | 559.2 |
| fr-es | pivot (fr-en → en-es) | PyTorch fp32 | 27.7 | 52.1 | 2484.8 | 4287.4 | 584.5 | 1210.8 |
| fr-es | pivot (fr-en → en-es) | CTranslate2 int8 | 27.8 | 52.0 | 375.4 | 652.6 | 149.0 | 563.4 |
| fr-hi | pivot (fr-en → en-hi) | PyTorch fp32 | 11.6 | 32.7 | 2435.3 | 4359.9 | 578.5 | 1199.0 |
| fr-hi | pivot (fr-en → en-hi) | CTranslate2 int8 | 11.4 | 32.1 | 362.2 | 622.0 | 147.5 | 568.1 |
| de-fr | pivot (de-en → en-fr) | PyTorch fp32 | 40.6 | 60.9 | 2577.6 | 4646.9 | 571.0 | 1083.7 |
| de-fr | pivot (de-en → en-fr) | CTranslate2 int8 | 40.4 | 60.7 | 417.5 | 686.1 | 145.6 | 562.4 |
| de-es | pivot (de-en → en-es) | PyTorch fp32 | 26.2 | 50.8 | 2650.8 | 4589.9 | 581.7 | 1103.0 |
| de-es | pivot (de-en → en-es) | CTranslate2 int8 | 26.1 | 50.8 | 410.5 | 685.2 | 148.3 | 566.7 |
| de-hi | pivot (de-en → en-hi) | PyTorch fp32 | 11.8 | 33.2 | 2371.4 | 4383.2 | 575.7 | 1096.2 |
| de-hi | pivot (de-en → en-hi) | CTranslate2 int8 | 11.6 | 33.0 | 310.9 | 528.7 | 146.8 | 568.3 |
| es-fr | pivot (es-en → en-fr) | PyTorch fp32 | 33.4 | 56.5 | 2397.1 | 4091.8 | 584.5 | 1107.9 |
| es-fr | pivot (es-en → en-fr) | CTranslate2 int8 | 34.0 | 56.4 | 401.9 | 710.0 | 149.0 | 568.0 |
| es-de | pivot (es-en → en-de) | PyTorch fp32 | 27.0 | 51.8 | 2896.4 | 5118.5 | 581.7 | 1105.4 |
| es-de | pivot (es-en → en-de) | CTranslate2 int8 | 27.0 | 51.7 | 436.1 | 772.7 | 148.3 | 567.1 |
| es-hi | pivot (es-en → en-hi) | PyTorch fp32 | 9.8 | 30.3 | 2941.9 | 5055.2 | 589.2 | 1113.8 |
| es-hi | pivot (es-en → en-hi) | CTranslate2 int8 | 9.6 | 30.1 | 417.6 | 705.8 | 150.3 | 571.0 |
| hi-fr | pivot (hi-en → en-fr) | PyTorch fp32 | 19.5 | 43.2 | 2472.4 | 4244.6 | 576.9 | 1155.3 |
| hi-fr | pivot (hi-en → en-fr) | CTranslate2 int8 | 19.2 | 43.0 | 372.4 | 613.9 | 147.1 | 574.6 |
| hi-de | pivot (hi-en → en-de) | PyTorch fp32 | 14.8 | 40.5 | 2263.9 | 3851.4 | 574.1 | 1208.0 |
| hi-de | pivot (hi-en → en-de) | CTranslate2 int8 | 14.8 | 40.5 | 346.9 | 581.6 | 146.4 | 574.1 |
| hi-es | pivot (hi-en → en-es) | PyTorch fp32 | 11.7 | 37.3 | 2372.5 | 4066.1 | 587.6 | 1173.4 |
| hi-es | pivot (hi-en → en-es) | CTranslate2 int8 | 11.6 | 37.1 | 355.8 | 609.3 | 149.8 | 578.8 |

Means over pairs (p50 = median of the per-pair p50 values):

| Pairs | Engine | Count | spBLEU | chrF | p50 ms |
|---|---|---:|---:|---:|---:|
| direct | PyTorch fp32 | 8 | 35.3 | 57.8 | 1252.3 |
| direct | CTranslate2 int8 | 8 | 35.1 | 57.5 | 169.4 |
| pivot | PyTorch fp32 | 12 | 22.3 | 45.5 | 2478.6 |
| pivot | CTranslate2 int8 | 12 | 22.2 | 45.3 | 388.6 |

CTranslate2 int8 minus PyTorch fp32, with paired bootstrap 95% intervals (1000 resamples, seed 12345). An interval containing 0 means no measurable difference.

| Pair | Δ spBLEU | 95% CI | Δ chrF | 95% CI |
|---|---:|---:|---:|---:|
| en-fr | -0.2 | [-0.5, +0.1] | -0.1 | [-0.4, +0.1] |
| en-de | -0.2 | [-0.6, +0.1] | -0.1 | [-0.3, +0.1] |
| en-es | -0.1 | [-0.3, +0.2] | -0.1 | [-0.2, +0.1] |
| en-hi | -0.6 | [-0.9, -0.3] | -0.9 | [-1.2, -0.5] |
| fr-en | -0.1 | [-0.4, +0.1] | -0.1 | [-0.3, +0.1] |
| de-en | -0.3 | [-0.6, -0.1] | -0.2 | [-0.4, -0.1] |
| es-en | -0.1 | [-0.4, +0.2] | -0.2 | [-0.3, -0.0] |
| hi-en | -0.2 | [-0.5, +0.1] | -0.2 | [-0.5, -0.0] |
| fr-de | -0.4 | [-0.7, -0.1] | -0.2 | [-0.4, +0.0] |
| fr-es | +0.0 | [-0.2, +0.2] | -0.1 | [-0.2, +0.1] |
| fr-hi | -0.2 | [-0.5, +0.1] | -0.6 | [-0.9, -0.2] |
| de-fr | -0.2 | [-0.6, +0.1] | -0.2 | [-0.4, +0.0] |
| de-es | -0.1 | [-0.4, +0.2] | -0.0 | [-0.2, +0.2] |
| de-hi | -0.2 | [-0.5, +0.1] | -0.2 | [-0.6, +0.2] |
| es-fr | +0.6 | [-0.1, +1.4] | -0.1 | [-0.3, +0.1] |
| es-de | -0.0 | [-0.3, +0.3] | -0.1 | [-0.3, +0.1] |
| es-hi | -0.2 | [-0.5, +0.1] | -0.2 | [-0.5, +0.1] |
| hi-fr | -0.3 | [-0.6, +0.0] | -0.2 | [-0.5, +0.0] |
| hi-de | -0.1 | [-0.3, +0.2] | -0.1 | [-0.3, +0.2] |
| hi-es | -0.1 | [-0.3, +0.2] | -0.2 | [-0.4, +0.0] |

- **Data:** FLORES-200 devtest, 1012 sentences per pair (seed 20261223), SHA-256 `b8b0b7678302…`.
- **Run:** 2026-12-24, AMD Ryzen 7 170 with Radeon Graphics, 8 cores / 16 threads, 15.3 GB RAM, Windows-11-10.0.26300-SP0, Python 3.12.10.
- **Settings, both engines:** 8 CPU threads, beam size per model (4; hi-en: 6), app batch size 8, one sentence per request, 3 warm-up sentences, translation cache off.
- **Versions:** torch 2.16.0+cpu, transformers 5.27.1, ctranslate2 4.9.4, sacrebleu 2.6.0.
- **spBLEU signature:** `nrefs:1|case:mixed|eff:no|tok:flores200|smooth:exp|version:2.6.0`
- **chrF signature:** `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
- **Weights MB:** weight files of every model on the route (two for a pivot). **Peak RSS:** whole evaluation process, including Python and library imports.
<!-- EVAL-RESULTS:END -->

### Running it

Run from `backend/`. It needs its own venv; the evaluation packages are not in the app's runtime lock.

```powershell
py -3.12 -m venv evaluation\.venv
evaluation\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
evaluation\.venv\Scripts\python.exe -m evaluation.run_eval --pilot    # 20 sentences per pair
evaluation\.venv\Scripts\python.exe -m evaluation.run_eval            # full devtest, resumable
evaluation\.venv\Scripts\python.exe -m evaluation.significance        # paired bootstrap 95% CIs
evaluation\.venv\Scripts\python.exe -m evaluation.make_table          # writes the table above
evaluation\.venv\Scripts\python.exe -m evaluation.examples hi-fr -n 3 # weakest sentences of a pair
```

- **Downloads:** the dataset, the scoring tokenizer, the models and the converted CTranslate2 models go to `backend/evaluation/.data/`, which is git-ignored.
- **Saving and resuming:** results are saved after every pair and engine. Running the same command again resumes; `--fresh` starts over.
- **Pilot results:** these stay in `.data/` and are never written to the README.
- **No mixing of runs:** a results file records hashes of the app's code and the evaluation's code. A run with different code or settings refuses to resume from it.
- **Confidence intervals:** `evaluation.significance` re-scores the saved outputs and checks that they reproduce the stored scores. It then computes paired bootstrap 95% intervals (1000 resamples) for the CTranslate2 − PyTorch difference in spBLEU and chrF.

### Dataset credit

- **Source:** [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) by Meta AI, downloaded from the original release (`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`). The download is pinned by SHA-256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`.
- **Licence:** [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Papers:**
  - NLLB Team et al., *No Language Left Behind: Scaling Human-Centered Machine Translation* (2022)
  - Goyal et al., *The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation* (2022)

## Serving measurements

These are measurements of the served app, taken separately from the [model evaluation](#model-evaluation) and not part of its results.

- **When and where:** measured on 2026-12-24 on one laptop, so they describe this machine only.
  - **Host:** AMD Ryzen 7 170, 8 cores / 16 threads, 15.3 GB RAM, Windows 11.
  - **Docker Desktop VM:** 16 vCPUs, 7.4 GiB.
- **Setup:** CPU, int8, the cache off for the latency runs.

### Startup and first request

| | Phase 4 image (PyTorch) | Runtime image (int8) |
|---|---|---|
| Backend image, disk usage (compressed download size) | 1.87 GB (402 MB) | 695 MB (159 MB), no torch |
| First en→fr request, models already on disk, no preloading | 4263 ms | 2514 ms |
| Second request | 505 ms | 64 ms |
| First en→fr request with `PRELOAD_MODELS=all` | — | 115 ms |

- **Preload time:** loading all 8 models took 7.5 s on the first start and 4.2 s after a restart.
- **SHA-256 check of `model.bin`:** it ran on every load and took 44–422 ms per model (about 74 MB each). The first files read were the slowest, which points to a cold disk cache; I didn't confirm the cause.
- **Docker image sizes**, as disk usage with the compressed download size in brackets (Docker Desktop counts the unpacked and compressed copies together):
  - convert: 1.99 GB (431 MB)
  - baked: 1.88 GB (692 MB). Its models layer is 656 MB unpacked.
- **Baked image:** run with `--network none`, `HF_HUB_OFFLINE=1` and no volumes, it became healthy in about 12 s. Preloading took 11.8 s. It translated en→fr and hi→fr.

### Memory (backend container)

Peak memory of the container's cgroup (which includes the file cache), after preloading and then translating 16 FLORES sentences per model with 2 clients at once:

| Models loaded | After preload | Peak after translating |
|---|---|---|
| 2 (`en-fr,fr-en`) | 276 MiB | 296 MiB |
| 8 (`all`) | 887 MiB | 930 MiB |

### Concurrency

The test is en→fr with FLORES devtest sentences, the cache and rate limit off, 12 requests per client after a warm-up. Each cell shows p50 latency / requests per second.

| `INFERENCE_THREADS` × `MAX_CONCURRENT_TRANSLATIONS` | 1 client | 2 clients | 4 clients |
|---|---|---|---|
| 1 × 1 | 344 ms / 2.6 | 687 ms / 2.9 | 1538 ms / 2.6 |
| 2 × 2 | 256 ms / 3.6 | 282 ms / 6.3 | 542 ms / 6.9 |
| 4 × 1 | 200 ms / 4.2 | 358 ms / 5.1 | 736 ms / 5.3 |
| **4 × 2 (default)** | 193 ms / 4.3 | 235 ms / 7.5 | 464 ms / 7.9 |
| 4 × 4 | 203 ms / 4.3 | 238 ms / 7.2 | 392 ms / 8.5 |
| 8 × 1 | 194 ms / 4.5 | 349 ms / 5.1 | 715 ms / 5.4 |
| 8 × 2 | 1878 ms / 0.5 | 2008 ms / 1.0 | 621 ms / 6.0 |
| 8 × 4 | 1811 ms / 0.6 | 2014 ms / 1.0 | 2169 ms / 1.7 |

- **Why 4 × 2 is the default:** it is as fast as 4 × 1 for a single user and handles 2 simultaneous users about 45% better, while using 8 of the 16 vCPUs.
- **Other options:**
  - 4 × 4 is slightly better with 4 clients but needs up to 16 threads.
  - 2 × 4 reached 9.1 requests/s with 4 clients, but each request is slower (255 ms p50 for one client).
- **8 threads with more than one concurrent translation (8 × 2, 8 × 4):** latency rose about 10×, and a rerun of 8 × 2 gave the same result. 4 × 4 uses the same total of 16 threads without the problem, so the total alone does not explain it. I didn't find the cause. Measure on your own host before raising `INFERENCE_THREADS`.
- **Quality check:** the first 50 devtest sentences of all 8 direct pairs, translated through the app with these settings, are identical (400/400) to the int8 outputs saved by the full evaluation.

## Model credits

The app uses the [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) models by Helsinki-NLP (University of Helsinki), trained on [OPUS](https://opus.nlpl.eu/) data:

- Jörg Tiedemann and Santhosh Thottingal, *OPUS-MT — Building open translation services for the World* (EAMT 2020)

The app serves them converted to CTranslate2 int8. Each licence below was read from the model card at the pinned revision (Hugging Face API and the card's `README.md`):

| Model | Licence |
|---|---|
| [Helsinki-NLP/opus-mt-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-fr-en](https://huggingface.co/Helsinki-NLP/opus-mt-fr-en) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-en-de](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) | CC-BY-4.0 |
| [Helsinki-NLP/opus-mt-de-en](https://huggingface.co/Helsinki-NLP/opus-mt-de-en) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-es-en](https://huggingface.co/Helsinki-NLP/opus-mt-es-en) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-en-hi](https://huggingface.co/Helsinki-NLP/opus-mt-en-hi) | Apache-2.0 |
| [Helsinki-NLP/opus-mt-hi-en](https://huggingface.co/Helsinki-NLP/opus-mt-hi-en) | Apache-2.0 |

- **en-de:** CC-BY-4.0 requires attribution, which this section provides.
- **Exact revisions:** the commits used are pinned in `backend/app/services/languages.py`.

## Updating dependencies

`backend/pyproject.toml` is the source of truth. After editing it, regenerate the lock files from `backend/`:

```powershell
pip install uv
.\scripts\lock-deps.ps1                # all four lock files; existing pins are kept
.\scripts\lock-deps.ps1 -KeepRuntime   # leave requirements.txt as it is
.\scripts\lock-deps.ps1 -Upgrade       # move every pin to the newest release
```

- **`requirements.txt`:** the runtime lock: the app with CTranslate2, no torch. Used by the runtime and baked images.
- **`requirements-convert.txt`:** adds torch, for model conversion and `INFERENCE_ENGINE=pytorch`. Used by the convert image.
- **`requirements-dev.txt`:** adds torch and the test tools.
- **`requirements-eval.txt`:** adds torch, sacrebleu and psutil, for the evaluation.

Without `-Upgrade`, the versions already in a lock file are kept, so changing one dependency does not move the others. The convert lock is constrained to the runtime pins, and the dev and eval locks to the convert pins. All four therefore agree on every shared package.

## Limitations

- **Slow first request without preloading:** with `PRELOAD_MODELS=none` (the local default), the first request for a model loads it: 2.5 s for en-fr, measured below. A pivoted pair needs two models. Compose preloads all of them.
- **Per-process state:** the cache and the rate limiter live in memory. With several workers or replicas, each has its own cache, and a client effectively gets the limit once per process. A shared store such as Redis would be needed. The cache sits behind an interface for this, but Redis is not implemented.
- **Rate limit behind a proxy:** the limit keys on the client IP. Behind a reverse proxy, uvicorn must trust the proxy (`FORWARDED_ALLOW_IPS`) for the real client IP to be used.
- **Pivot quality:** pivoting through English can lose nuance compared with a direct model.
- **Sentence splitting:** the splitter is rule-based. Abbreviations outside its short list can still end a sentence early.
- **CPU only tested:** CTranslate2 needs the CUDA 12 libraries (cuBLAS) for a GPU, and the Docker image does not include them. `MODEL_DEVICE=auto` falls back to CPU when they are missing. GPU inference was not tested.
- **Strict readiness:** with CTranslate2, `/ready` stays 503 until all 8 converted models exist, even if only some pairs are needed.
- **Pinned model revisions:** each model is pinned to a Hugging Face commit that provides `safetensors` weights. The original `.bin` files are legacy pickles that current torch refuses to load. Changing a model means updating its revision in `app/services/languages.py` and running the converter again.
- **Python 3.12 only:** the lock files support only Python 3.12.
