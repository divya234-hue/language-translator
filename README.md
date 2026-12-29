# AI Language Translator

[![CI](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml/badge.svg)](https://github.com/divya234-hue/language-translator/actions/workflows/ci.yml)

A full-stack translator for English, French, German, Spanish and Hindi. It runs its own MarianMT models behind a FastAPI backend, with a React + TypeScript frontend. There is no third-party translation API and no API key.

<img src="docs/screenshot.png" alt="Hindi to French translation in the app" width="480">

## Highlights

- **6.65× faster** CPU inference after moving from PyTorch to CTranslate2 int8 (median over 20 language pairs)
- **3.9× smaller** model weights, with a 0.23-point drop in mean spBLEU across the 8 direct models
- **Evaluated** on FLORES-200: 20 pairs, 1,012 sentences each, with 95% confidence intervals
- **Backend image** cut from 1.87 GB to 695 MB by removing PyTorch from the runtime
- **Known weakness:** translation into Hindi scores lowest ([details](#evaluation))

## Quick start

Requires Docker Desktop with Compose v2.

```powershell
git clone https://github.com/divya234-hue/language-translator.git
cd language-translator
docker compose up --build -d
```

Open http://localhost:8080. The API docs are at http://localhost:8000/docs.

The first start downloads about 2.3 GB of models and converts them to int8, so it takes several minutes. Later starts reuse them. Stop the app with `docker compose down`.

If a port is taken, choose others:

```powershell
$env:BACKEND_PORT = "8081"; $env:FRONTEND_PORT = "8090"
docker compose up --build -d
```

## Features

- **20 language pairs from 8 models.** Pairs without English are translated through it, for example Hindi → English → French.
- **Long text** is split into sentences and translated in batches. Paragraph breaks are kept.
- **Non-blocking inference.** Models run in worker threads, so the API keeps answering during a translation.
- **LRU + TTL cache** for repeated requests, and a **per-client rate limit**.
- **Safe model loading.** Models are pinned to exact revisions, loaded from `safetensors` and checked by SHA-256.
- **JSON logs** with request IDs and latency. The user's text is never logged.
- **UI:** language swap, copy, text-to-speech, character counter and local history.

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

| Part | Location |
|---|---|
| HTTP routes, rate limit, error mapping | `backend/app/routes/` |
| Translation flow, cache, sentence splitting, engines | `backend/app/services/` |
| Model conversion to int8 | `backend/app/convert_models.py` |
| Evaluation | `backend/evaluation/` |
| React app | `frontend/src/` |

**Tech stack:** Python 3.12, FastAPI, CTranslate2, Hugging Face Transformers (tokenizer), PyTorch (conversion and evaluation only), React 19, TypeScript, Vite, Tailwind CSS, Docker, GitHub Actions.

## Evaluation

All 20 pairs were translated through the app's own code and scored on the full FLORES-200 devtest, for both engines, with the same sentences, beam size and thread count.

| 8 direct models | PyTorch fp32 | CTranslate2 int8 |
|---|---:|---:|
| Mean spBLEU | 35.32 | 35.09 |
| Mean chrF | 57.76 | 57.52 |
| Median p50 latency per sentence | 1252 ms | 169 ms |
| Total weights | 2318.8 MB | 591.6 MB |

- **Speed:** int8 was 6.65× faster (median over all 20 pairs, range 5.73× to 9.40×).
- **Quality:** in 3 of the 20 pairs the 95% interval for the spBLEU difference excludes 0: en-hi (−0.61), fr-de (−0.38) and de-en (−0.33). All three are slightly worse with int8.
- **Weakest direction:** the 4 pairs into Hindi average 11.61 spBLEU, against 36.40 for the 12 pairs without Hindi. Do not rely on Hindi output without review.
- **Hardware:** one laptop CPU (AMD Ryzen 7 170, 8 cores), in light use during the run, so latencies are approximate.
- **Metric:** spBLEU uses the FLORES-200 tokenizer. It is not comparable with the BLEU scores on the model cards.

<details>
<summary>Full results for all 20 pairs, with confidence intervals</summary>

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

</details>

<details>
<summary>How to rerun the evaluation</summary>

Run from `backend/`, in a separate venv:

```powershell
py -3.12 -m venv evaluation\.venv
evaluation\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
evaluation\.venv\Scripts\python.exe -m evaluation.run_eval --pilot    # 20 sentences per pair
evaluation\.venv\Scripts\python.exe -m evaluation.run_eval            # full devtest, resumable
evaluation\.venv\Scripts\python.exe -m evaluation.significance        # 95% confidence intervals
evaluation\.venv\Scripts\python.exe -m evaluation.make_table          # writes the table above
```

- The full run took about 14 hours on the laptop above. It saves after every pair and resumes if interrupted.
- The dataset is pinned by SHA-256 and stored in `backend/evaluation/.data/`, which is git-ignored.
- The raw results are in `backend/evaluation/results/flores200-devtest.json`.

</details>

## Serving performance

Measured separately from the evaluation, in Docker on the same laptop.

| | Earlier PyTorch image | Current int8 image |
|---|---:|---:|
| Backend image on disk | 1.87 GB | 695 MB |
| First request, no preloading | 4263 ms | 2514 ms |
| First request, models preloaded | not measured | 115 ms |
| Peak memory, all 8 models | not measured | 930 MiB |

<details>
<summary>Concurrency measurements</summary>

English → French, cache and rate limit off. Each cell shows p50 latency / requests per second.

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

The default, 4 threads × 2 translations, is as fast as 4 × 1 for one user and serves two users about 45% better. With 8 threads and 2 or more concurrent translations, latency rose about 10× in most runs. The cause is not known, so measure on your own host before raising `INFERENCE_THREADS`.

</details>

## Local development

Requires Python 3.12 and Node.js. Commands are for Windows PowerShell.

**Backend**

```powershell
cd backend
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m app.convert_models    # once: downloads and converts the 8 models
python -m uvicorn app.main:app --reload --port 8000
```

**Frontend**, in a second terminal

```powershell
cd frontend
npm ci
npm run dev    # http://localhost:5173
```

Transformers prints `PyTorch was not found` when torch is not installed. This is expected, because the app uses only its tokenizer.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/translate` | Translate text |
| `GET /api/languages` | Supported languages and the text limit |
| `GET /health` | The process is running |
| `GET /ready` | All models are available and preloading has finished; otherwise 503 with the reason |

```text
POST /api/translate
{"text": "Hello, how are you?", "source_language": "en", "target_language": "fr"}

200 OK
{"translated_text": "Bonjour, comment allez-vous ?",
 "source_language": "en", "target_language": "fr"}
```

| Status | When |
|---|---|
| 400 | Unsupported language, or source and target are the same |
| 422 | Text is empty or too long |
| 429 | Rate limit exceeded; `Retry-After` gives the seconds to wait |
| 500 | Inference failed |
| 503 | A model could not be loaded |

## Configuration

Every setting has a default. To change one, copy `backend\.env.example` to `backend\.env`, or `frontend\.env.example` to `frontend\.env`.

<details>
<summary>Backend settings</summary>

| Variable | Default | Meaning |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated browser origins allowed to call the API |
| `INFERENCE_ENGINE` | `ctranslate2` | `ctranslate2` (int8 models from `MODELS_DIR`) or `pytorch` (needs torch from `requirements-convert.txt`) |
| `MODELS_DIR` | `backend/models` | Where the converted int8 models are stored |
| `INFERENCE_THREADS` | `4` | CPU threads per translation (`0` = the library's default) |
| `MAX_CONCURRENT_TRANSLATIONS` | `2` | Translations running model code at the same time. See [Serving performance](#serving-performance) |
| `PRELOAD_MODELS` | `none` | `none`, `all`, or pairs such as `en-fr,hi-en` to load at startup |
| `MODEL_DEVICE` | `auto` | `auto` (CUDA if it is usable, else CPU), `cpu` or `cuda`. With CTranslate2, "usable" means the CUDA 12 cuBLAS library loads, not only that a GPU exists |
| `MAX_TEXT_LENGTH` | `1000` | Maximum characters per request. The frontend reads it from `/api/languages` |
| `CACHE_MAX_ENTRIES` | `500` | Translation cache size (`0` disables the cache) |
| `CACHE_TTL_SECONDS` | `3600` | Lifetime of a cache entry |
| `RATE_LIMIT_ENABLED` | `true` | Turn the rate limit on or off |
| `RATE_LIMIT_REQUESTS` | `30` | Requests allowed per client per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Length of the sliding window |

</details>

<details>
<summary>Frontend and Docker Compose settings</summary>

`VITE_API_URL` (default `http://localhost:8000`) is the backend URL used by the frontend. It is read at build time.

| Variable | Default | Meaning |
|---|---|---|
| `BACKEND_PORT` | `8000` | Host port for the backend |
| `FRONTEND_PORT` | `8080` | Host port for the frontend |
| `CORS_ORIGINS` | `http://localhost:${FRONTEND_PORT}` | Passed to the backend |
| `PRELOAD_MODELS` | `all` | Passed to the backend |
| `HF_HUB_OFFLINE` | `0` | For the convert job: `1` = convert only from the `hf-cache` volume, never download. The backend never downloads |

</details>

<details>
<summary>Docker images and volumes</summary>

- **`convert`:** a one-time job with torch. It writes the int8 models to the `models` volume and exits. If it fails, the backend does not start.
- **`runtime`:** the backend, without torch. It mounts the models read-only and never downloads anything.
- **`baked`:** an optional backend image with the models built in, for hosts that run a single container.
- **Security:** containers run as non-root users with a read-only filesystem and no Linux capabilities.
- **Volumes:** `models` and `hf-cache` survive `docker compose down`. Adding `-v` deletes them.

```powershell
docker build --target baked -t language-translator-backend:baked backend
docker run -d -p 8000:8000 -e CORS_ORIGINS=http://localhost:8080 language-translator-backend:baked
```

</details>

<details>
<summary>Updating dependencies</summary>

`backend/pyproject.toml` is the source of truth. After editing it, regenerate the four hash-pinned lock files from `backend/`:

```powershell
pip install uv
.\scripts\lock-deps.ps1             # keeps existing pins
.\scripts\lock-deps.ps1 -Upgrade    # moves every pin to the newest release
```

</details>

## Testing

```powershell
# backend
ruff check .
ruff format --check .
pytest --cov

# frontend
npm run lint
npm test
npm run build
```

The backend tests use a fake engine, so they need no network or model files. Coverage must stay at 95% or higher. To also test the real models:

```powershell
$env:RUN_SLOW_TESTS = "1"; pytest -m slow -s; Remove-Item Env:RUN_SLOW_TESTS
```

GitHub Actions runs the lint, tests and build on every pull request and push to `main`, checks that the backend works without torch, and audits the dependencies.

## Limitations

- Translation into Hindi is weak, and can change the meaning of a sentence.
- Translating through English takes about twice as long and can carry over errors from the first step.
- The cache and rate limit live in memory, so several backend instances would not share them. A shared store such as Redis would be needed.
- Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` so that the rate limit sees the real client IP.
- Only CPU inference was tested.

## Credits

- **Models:** [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) by Helsinki-NLP, University of Helsinki (Tiedemann and Thottingal, 2020), converted to int8. Seven are Apache-2.0 and `opus-mt-en-de` is CC-BY-4.0.
- **Dataset:** [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) by Meta AI (NLLB Team et al., 2022; Goyal et al., 2022), [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is not included in this repository.

<details>
<summary>Licence of each model</summary>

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

</details>
