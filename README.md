# AI Language Translator

[![CI](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml/badge.svg)](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml)

A full-stack translation web app. A FastAPI backend runs Helsinki-NLP MarianMT models locally with Hugging Face Transformers and PyTorch, so there is no third-party translation API and no API key. A React + TypeScript frontend calls it over REST.

![Screenshot of the translator UI](docs/screenshot.png)

> **Live demo:** _placeholder — no public deployment yet._

## Features

- Translation between English, French, German, Spanish and Hindi. Any two different languages can be paired. Pairs without English (for example Hindi → French) are translated through English (hi → en → fr).
- The backend is the single source of truth for languages and the text limit (`GET /api/languages`). The UI loads both from it and shows loading and error states.
- Long text is split into sentences and translated in batches. Paragraph breaks are kept and nothing is truncated. Pieces with no letters or digits in any script (".", "?!", emoji) are copied through unchanged without calling the model. `।` and `॥` end Hindi sentences. Common abbreviations (Dr., Mr., Mrs., Ms., Prof., e.g., i.e.) and decimals such as 3.5 do not.
- Model loading and inference run in a worker thread, so a translation never blocks other requests such as `/health`. Each model loads only once, even under simultaneous first requests.
- Thread-safe in-memory LRU + TTL translation cache behind a small interface.
- Per-client rate limit on `POST /api/translate` (429 with `Retry-After`).
- JSON logs with request ID, language pair, latency and cache hit/miss. The user's text is never logged.
- `/health` (liveness) and `/ready` (readiness) endpoints.
- UI: language swap, copy to clipboard, text-to-speech playback, character counter, and a translation history kept in `localStorage`.
- Docker images for both services and a `docker-compose.yml` that starts them together.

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
        T -->|worker thread| H[Transformers MarianMT<br/>PyTorch CPU / CUDA]
    end

    H --> HF[(Hugging Face model cache<br/>downloaded on first use)]
```

| Layer | Location | Responsibility |
|---|---|---|
| Routes | `backend/app/routes/` | HTTP endpoints, rate limiting, mapping domain errors to status codes |
| Models | `backend/app/models/` | Pydantic request and response schemas, text validation |
| Services | `backend/app/services/` | Languages and routes, sentence splitting, cache, model loading and inference |
| Exceptions | `backend/app/exceptions.py` | Domain errors raised by services. Services never import `HTTPException` |
| Frontend | `frontend/src/` | React components, `useLanguages` hook, API client, history storage |

## Tech stack

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Vitest, React Testing Library
- **Backend:** Python 3.12, FastAPI, Pydantic, pydantic-settings, uvicorn
- **Machine learning:** Hugging Face Transformers, PyTorch (CPU build by default), MarianMT models from Helsinki-NLP
- **Tooling:** pytest, pytest-cov, ruff, ESLint, uv (lock files), pip-audit, npm audit, GitHub Actions, Docker, nginx

## Local setup (Windows PowerShell)

### Backend

Requires Python 3.12. The lock files are generated for 3.12, which matches the Docker image.

```powershell
cd backend
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt     # or requirements.txt for runtime only
uvicorn app.main:app --reload --port 8000
```

- `requirements.txt` and `requirements-dev.txt` are hash-pinned lock files. They pull CPU-only PyTorch from `https://download.pytorch.org/whl/cpu`.
- The first request for each language pair downloads its model from Hugging Face (a few hundred MB each) into `%USERPROFILE%\.cache\huggingface`.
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

### Images

- **Backend:**
  - Built on `python:3.12-slim`, installing the hash-pinned `requirements.txt`.
  - Runs as a non-root user (`app`, uid 10001).
  - Its healthcheck calls `/ready`.
- **Frontend:**
  - A multi-stage build: Node builds the Vite bundle, then `nginx-unprivileged` serves it on port 8080 as a non-root user.
  - `VITE_API_URL` is a build argument, because Vite inlines it at build time.

Both containers run with a read-only root filesystem, all Linux capabilities dropped and `no-new-privileges`. The frontend starts only after the backend is healthy.

### Model cache volume

- **Where models go:** they download into the named volume `hf-cache`, mounted at `/data/huggingface` (`HF_HOME`). The volume is owned by the non-root user, so it is writable even though the rest of the filesystem is read-only.
- **Restarts:** the volume survives `docker compose down`, `up` and rebuilds, so models are downloaded only once.
- **Running offline:** to start without network access once the models you need are cached, run `$env:HF_HUB_OFFLINE = "1"; docker compose up -d`.
- **Clearing the cache:** to delete the downloaded models, run `docker compose down -v`.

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

- **When it returns 200:** startup has finished, the runtime checks have passed (torch ≥ 2.6, and the configured device exists) and the app is not shutting down. The response is `{"status": "ready", "device": "cpu", "loaded_models": [...]}`.
- **What it does not mean:** models load lazily on the first request for each pair, so "ready" does not mean any model is in memory. `loaded_models` shows which ones are.
- **When it returns 503:** the response is `{"status": "not_ready", "reasons": [...]}`.

## Configuration

### Backend settings

The backend reads these environment variables, or `backend\.env`, through pydantic-settings. `backend\.env.example` lists exactly these keys, and a test fails if the two disagree.

| Variable | Default | Meaning |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated browser origins allowed to call the API |
| `MODEL_DEVICE` | `auto` | `auto` (CUDA if available, else CPU), `cpu` or `cuda` |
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
| `HF_HUB_OFFLINE` | `0` | `1` = load models from the volume only, never download |

## Testing

### Backend

```powershell
cd backend
.\venv\Scripts\Activate.ps1
ruff check .
ruff format --check .
pytest --cov --cov-report=term-missing
```

- **Mocked model:** the test suite mocks the tokenizer and model and blocks downloads, so it needs no network and no model files.
- **Coverage:** must stay at or above 95% (`fail_under` in `pyproject.toml`).

Opt-in real-model tests (they download en-fr and hi-en):

```powershell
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

`.github/workflows/ci.yml` runs on pull requests and on pushes to `main`. It has three jobs:

- **Backend:** checks that the Python version matches the Dockerfile, installs from the lock file, then runs ruff (lint and format check) and pytest with coverage.
- **Frontend:** `npm ci`, ESLint, Vitest and the production build.
- **Dependency audit:** `pip-audit` and `npm audit`. This job is non-blocking, so a newly published advisory does not block unrelated merges.

No job downloads a model.

## Model evaluation

`backend/evaluation/` measures translation quality and speed for all 20 language pairs: 8 direct, and 12 pivoted through English.

- **What it runs:** the app's own translation path (`translate_text`: splitting, chunking, batching, pivoting). The translation cache is off, and the HTTP layer with its rate limit is not involved.
- **What it compares:**
  - **PyTorch fp32:** the app as deployed.
  - **CTranslate2 int8:** the same pinned models, converted. Only the model load and the generate call are swapped.
- **Fair comparison:** both engines use the same sentences, beam size (each model's own setting, 4), batch size, CPU thread count and warm-up. Runs happen one at a time, each in its own process.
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

<!-- EVAL-RESULTS:START -->
_No results yet. The table is generated from `backend/evaluation/results/flores200-devtest.json` by `python -m evaluation.make_table` after the full run._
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

## Updating dependencies

`backend/pyproject.toml` is the source of truth. After editing it, regenerate the lock files from `backend/`:

```powershell
pip install uv
.\scripts\lock-deps.ps1                # all three lock files
.\scripts\lock-deps.ps1 -KeepRuntime   # only requirements-dev.txt and requirements-eval.txt
```

- **`requirements.txt`:** the runtime lock, used by the app and the Docker image.
- **`requirements-dev.txt`:** adds the test tools.
- **`requirements-eval.txt`:** adds sacrebleu, ctranslate2 and psutil for the evaluation.

The dev and eval locks are constrained to the exact runtime versions.

## Limitations

- **Slow first request per pair:** models load lazily, so the first request for each pair downloads and loads its model. A pivoted pair needs two models.
- **Per-process state:** the cache and the rate limiter live in memory. With several workers or replicas, each has its own cache, and a client effectively gets the limit once per process. A shared store such as Redis would be needed. The cache sits behind an interface for this, but Redis is not implemented.
- **Rate limit behind a proxy:** the limit keys on the client IP. Behind a reverse proxy, uvicorn must trust the proxy (`FORWARDED_ALLOW_IPS`) for the real client IP to be used.
- **Pivot quality:** pivoting through English can lose nuance compared with a direct model.
- **Sentence splitting:** the splitter is rule-based. Abbreviations outside its short list can still end a sentence early.
- **CPU by default:** the lock file and Docker image install CPU-only PyTorch, and one inference runs at a time per process. GPU use needs a CUDA build of torch.
- **Pinned model revisions:** each model is pinned to a Hugging Face commit that provides `safetensors` weights. The original `.bin` files are legacy pickles that current torch refuses to load. Changing a model means updating its revision in `app/services/languages.py`.
- **Python 3.12 only:** the lock files support only Python 3.12.
- **No quality numbers yet:** no translation quality benchmarks have been measured for this project yet.
