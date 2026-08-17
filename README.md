# Dhvani — Voice-Enabled Multilingual RAG

> Ask naturally. Verify everything.

Dhvani is a voice-first retrieval-augmented generation system for English, Hindi, and Tamil. It transcribes with Sarvam Saaras v3, routes by detected language, retrieves with dense + BM25 reciprocal-rank fusion and reranking, generates through Cerebras with automatic Groq fallback, and records every graph node to a queryable SQLite trace.

![Chunking ablation](backend/artifacts/chunking_ablation.png)

## Current verification status

| Check | Result |
|---|---|
| Backend unit tests | **12 passed** |
| Guardrail adversarial cases | **9/9 passed** |
| Frontend production build | **Passed** (Next.js 16.3.1) |
| Offline multilingual benchmark | **60 queries completed** |
| Live Sarvam/Cerebras/Groq benchmark | **Not run — API keys are not present** |
| Hosted end-to-end smoke test | **Not run — deployment credentials are not present** |

The checked-in benchmark is an honestly labeled offline smoke baseline over the small sample corpus. It is not represented as provider performance or proof of the official end-to-end target. Run the live commands below before submission.

## Architecture

```mermaid
flowchart LR
    A[Microphone] --> B[Sarvam Saaras v3 STT]
    B --> C[Language detect and unsafe pre-check]
    C --> D[Dense multilingual embeddings]
    C --> E[BM25 sparse search]
    D --> F[Reciprocal-rank fusion]
    E --> F
    F --> G[Cross-encoder rerank top 10]
    G --> H{Context sufficient?}
    H -- no --> R[Grounded refusal]
    H -- yes --> I[Cerebras primary]
    I -. timeout or failure .-> J[Groq fallback]
    I --> K[Claim groundedness postcheck]
    J --> K
    K --> L[Streamed answer and evidence]
    K -- fail --> R
    B -. all node I/O, latency, retries .-> T[(SQLite trace)]
    C -.-> T
    G -.-> T
    H -.-> T
    I -.-> T
    K -.-> T
```

The orchestration is an explicit typed LangGraph in `backend/app/pipeline.py`, with six nodes: `transcribe`, `classify_intent`, `retrieve`, `grounding_check`, `generate`, and `postcheck`. Each node has a timeout, exponential retry, typed state, and trace event. Unsafe or insufficient-context states route to `refuse`.

## Retrieval and multilingual behavior

- **Languages:** English (`en`), Hindi (`hi`), and Tamil (`ta`) are the tested core. Telugu and Bengali script detection and response templates are also present.
- **STT:** Saaras v3 uses `mode=transcribe`, preserving the spoken language. The endpoint accepts browser-recorded WebM audio.
- **Dense retrieval:** `intfloat/multilingual-e5-small` runs locally when the `ml` extra is installed. A deterministic hash encoder is used only in dependency-light offline tests.
- **Sparse retrieval:** local BM25 over the identical chunk set.
- **Fusion/rerank:** reciprocal-rank fusion followed by `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over ten candidates.
- **Language routing:** same-language candidates receive a boost and are returned first; English/mismatched chunks remain a documented fallback when same-language coverage is thin.
- **Generation:** the prompt requires the detected language and numbered evidence citations. Cerebras is primary; Groq is retried automatically if the primary errors or times out.

### Chunking strategies

All strategies implement one interface and preserve `language`, `source_passage_id`, `position`, and relevance metadata:

1. Fixed 256-token windows with 15% overlap.
2. Semantic sentence groups split at embedding-similarity breakpoints.
3. Passage-native boundaries from MSMARCO-XI.
4. Metadata-aware 220-token windows with language/source/position fields.

The included ablation is a real run over 20 English/Hindi/Tamil queries and the small offline evaluation corpus. Because those passages are short, the result should be treated as a harness validation; rerun against the ingested MSMARCO-XI subset for the final submission.

| Strategy | Chunks | Queries | Recall@3 | Recall@5 | Precision@3 |
|---|---:|---:|---:|---:|---:|
| fixed | 15 | 20 | 1.000 | 1.000 | 0.333 |
| semantic | 18 | 20 | 1.000 | 1.000 | **0.367** |
| native | 15 | 20 | 1.000 | 1.000 | 0.333 |
| metadata | 15 | 20 | 1.000 | 1.000 | 0.333 |

Raw evidence: [CSV](backend/artifacts/chunking_ablation.csv) · [Markdown](backend/artifacts/chunking_ablation.md) · [PNG](backend/artifacts/chunking_ablation.png)

## Latency evidence

The runner logs each query and reports P50/P70/P90/P100 by provider, language, and stage. The checked-in offline run used 60 queries: 30 English, 15 Hindi, and 15 Tamil.

| Mode | Stage | P50 | P70 | P90 | P100 |
|---|---|---:|---:|---:|---:|
| offline-extractive | Retrieval | 0.328 ms | 0.360 ms | 0.382 ms | 0.468 ms |
| offline-extractive | Generation | 0.028 ms | 0.030 ms | 0.034 ms | 0.041 ms |
| offline-extractive | Total harness | 4.959 ms | 5.213 ms | 6.303 ms | 9.180 ms |

![Offline latency chart](backend/artifacts/latency_offline_default.png)

Raw evidence: [all percentiles by language](backend/artifacts/latency_summary_offline_default.md) · [raw 60-query CSV](backend/artifacts/latency_raw_offline_default.csv)

### What “under 200 ms” means

The official task document says the full process through final output should complete under 200 ms. We therefore report both:

- `retrieve`: local dense + sparse retrieval, RRF, and reranking; and
- `total`: the complete harness wall time, with STT and generation shown separately.

The offline retrieval number is below 200 ms, but it does **not** establish official compliance because it excludes network STT and live generation. The final claim must use live end-to-end measurements from representative audio queries. Do not replace this qualification with an unsupported number.

Run both live providers with the same queries:

```bash
cd backend
../.venv/bin/python -m scripts.benchmark --queries 60 --mode live --provider cerebras
../.venv/bin/python -m scripts.benchmark --queries 60 --mode live --provider groq
```

Each command fails closed if its API key is absent. It writes provider-specific raw CSV, percentile Markdown/CSV, SQLite traces, and a PNG chart under `backend/artifacts/`.

## Guardrails

| Type | Enforcement |
|---|---|
| Unsafe input | Regex/policy pre-check before retrieval; immediate refusal |
| Off-topic or thin evidence | Minimum rerank/fusion threshold before generation |
| Hallucinated generation | Token/entity-style overlap groundedness check after generation |
| UI state | Green “checks passed” or orange “guardrail fired” badge |

The evidence harness deliberately ran three cases for each class. All **9/9 passed**, including a forced hallucinating provider for the postcheck.

[Expected vs actual table](backend/artifacts/guardrail_cases.md) · [machine-readable results](backend/artifacts/guardrail_cases.json)

## Cold-clone setup

Prerequisites: Python 3.11–3.13, Node.js 20+, and enough disk for the selected dataset/model cache.

```bash
git clone <your-repository-url>
cd <repository>
cp .env.example .env
make install PYTHON=python3.12
```

Add `SARVAM_API_KEY`, `CEREBRAS_API_KEY`, and `GROQ_API_KEY` to `.env`. Keep `APP_MODE=offline` for the keyless smoke mode; set it to `live` for the real pipeline.

If the core environment already exists but `datasets` is missing, install only the ingestion dependencies:

```bash
make install-data
```

From the **repository root**, ingest a bounded English/Hindi/Tamil corpus from `ai4bharat/MSMARCO-XI`. MSMARCO-XI has Indic configurations such as `hi` and `ta`; English passages are derived from the paired `English_passages` field rather than a nonexistent `en` configuration:

```bash
./.venv/bin/python -m scripts.ingest_msmarco \
  --languages en hi ta --limit 1000 --strategy metadata \
  --output backend/data/index/chunks.jsonl
```

The equivalent shortcut is `make ingest`. If your terminal is already inside `backend/`, omit `cd backend` and use `../.venv/bin/python` with `--output data/index/chunks.jsonl`.

Then set `CORPUS_PATH=backend/data/index/chunks.jsonl` when launching from the repository root, or `CORPUS_PATH=data/index/chunks.jsonl` when launching from `backend/`.

Run the application in two terminals:

```bash
make backend
make frontend
```

These targets also work from inside `backend/`; its local Makefile forwards repository-level commands where needed.

Open `http://localhost:3000`. Text queries work in offline mode. Microphone transcription requires a Sarvam key and `APP_MODE=live`.

### Verification commands

```bash
make test
make ablation
make benchmark
cd frontend && npm run build
```

### API surface

| Endpoint | Purpose |
|---|---|
| `GET /health` | Mode, corpus size, and provider readiness |
| `POST /api/transcribe` | Multipart audio → Saaras transcript/language |
| `POST /api/voice/stream` | Audio through the complete traced graph with SSE output |
| `POST /api/query` | Full structured pipeline response |
| `POST /api/query/stream` | SSE answer tokens followed by final evidence payload |
| `GET /api/runs/{run_id}` | Full node-by-node trace dashboard payload |

## Deployment

The repository contains a backend Dockerfile, a Render blueprint, and Vercel configuration.

1. Push the final repository to GitHub.
2. Create the Render service from `render.yaml`; add the three API keys as secrets.
3. Import `frontend/` into Vercel; set `NEXT_PUBLIC_API_URL` to the Render HTTPS URL.
4. Restrict backend CORS to the final Vercel hostname.
5. Run four live smoke tests: English voice, Hindi voice, a grounded Tamil/text query, and an unsafe/off-topic refusal.
6. Run both live benchmark commands from a stable client and commit the resulting evidence.

No deployment is claimed from this workspace because no GitHub/Render/Vercel credentials or API keys were available.

## Demo runbook

For the highest-leverage 60–90 seconds:

1. Ask a Hindi voice question and let the detected transcript remain visible.
2. Point to Hindi-first retrieved passages and scores.
3. Show the streamed Hindi answer and green groundedness badge.
4. Open the trace link to show per-node inputs, outputs, retries, and latency.
5. Ask an unsafe or unrelated question and show the visible refusal.
6. Switch provider configuration or temporarily disable Cerebras to demonstrate Groq fallback.

## Official submission checklist

- [ ] Final GitHub repository link
- [ ] Live working frontend/backend link tested end to end
- [ ] Submission form: <https://forms.gle/MNvCjcv23Hn2Eeu58>
- [ ] Video 1: 90-second team/process video
- [ ] Video 2: end-to-end product demo with at least one non-English query
- [ ] Every individual team member posts **both videos** on Instagram, X, and LinkedIn
- [ ] Every post on every platform includes `#RAGInGoa`
- [ ] At least one Instagram account is public
- [ ] Submit only once; resubmissions are not allowed
- [ ] Deadline: **August 22, 2026, 11:59 PM** (timezone was not specified in the task document)

## Repository map

```text
backend/app/                 FastAPI, LangGraph, retrieval, providers, guardrails, traces
backend/scripts/             MSMARCO-XI ingestion, ablation, benchmark, guardrail harness
backend/tests/               Unit and adversarial tests
backend/artifacts/           Raw measured evidence and charts
frontend/app/                Voice-first Next.js interface
render.yaml                  Backend deployment blueprint
.env.example                 Secret-free configuration contract
```

## Dataset and provider references

- [AI4Bharat MSMARCO-XI](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI)
- [Sarvam Saaras speech-to-text](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/overview)
- [Cerebras Chat Completions](https://inference-docs.cerebras.ai/api-reference/chat-completions)
- [Groq Chat Completions](https://console.groq.com/docs/text-chat)
