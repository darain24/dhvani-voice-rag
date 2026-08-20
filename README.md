# Dhvani — Voice-Enabled Multilingual RAG

> Ask naturally. Verify everything.

Dhvani is a voice-first retrieval-augmented generation system for ten languages: English, Hindi, Tamil, Telugu, Bengali, Gujarati, Marathi, Kannada, Malayalam, and Punjabi. It transcribes with Sarvam Saaras v3 with a single-attempt Groq Whisper fallback, routes by detected language, retrieves with dense + BM25 reciprocal-rank fusion and reranking, generates through Cerebras, and records every graph node to a queryable SQLite trace. Paid provider calls are never automatically retried.

![Chunking ablation](backend/artifacts/chunking_ablation.png)

## Current verification status

| Check | Result |
|---|---|
| Backend unit tests | **71 passed** |
| Ten-language corpus | **100,170 embedded chunks; 30,000-chunk fast primary index** |
| Real MSMARCO-XI retrieval evaluation | **96% Hit@5; 100% top-result language precision** |
| Guardrail adversarial cases | **9/9 passed** |
| Frontend production build | **Passed** (Next.js 16.3.1) |
| Offline multilingual benchmark | **60 queries completed** |
| Live provider smoke test | **Groq text/voice passed; Sarvam account currently returns HTTP 402** |
| Hosted end-to-end smoke test | **Not run — deployment credentials are not present** |

The checked-in benchmark is an honestly labeled offline smoke baseline over the small sample corpus. It is not represented as provider performance or proof of the official end-to-end target. Run the live commands below before submission.

## Architecture

```mermaid
flowchart LR
    A[Microphone] --> B[Sarvam Saaras v3 STT]
    B --> C[Language detect and unsafe pre-check]
    C --> D[Balanced 30k dense plus BM25 index]
    C --> E[Per-language candidate search]
    D --> F[Reciprocal-rank fusion]
    E --> F
    F --> G[Cross-encoder rerank top 10]
    G --> H{Context sufficient?}
    H -- no --> X[Full 100,170-chunk index, rerank top 50]
    X --> Y{Context sufficient?}
    Y -- no --> R[Grounded refusal]
    Y -- yes --> I[Cerebras]
    H -- yes --> I
    I --> K[Claim groundedness postcheck]
    K --> L[Streamed answer and evidence]
    K -- fail --> R
    B -. all node I/O, latency, retries .-> T[(SQLite trace)]
    C -.-> T
    G -.-> T
    H -.-> T
    I -.-> T
    K -.-> T
```

The orchestration is an explicit typed LangGraph in `backend/app/pipeline.py`, with six processing nodes: `transcribe`, `classify_intent`, `retrieve`, `grounding_check`, `generate`, and `postcheck`, plus a refusal node. Each node has a timeout, typed state, and trace event. It executes once per request—there is no retry loop that can multiply Sarvam or Cerebras credit use. Unsafe or insufficient-context states route to `refuse`.

## Retrieval and multilingual behavior

- **Languages:** English (`en`), Hindi (`hi`), Tamil (`ta`), Telugu (`te`), Bengali (`bn`), Gujarati (`gu`), Marathi (`mr`), Kannada (`kn`), Malayalam (`ml`), and Punjabi (`pa`). All ten exist in MSMARCO-XI and Sarvam Saaras.
- **STT:** Saaras v3 uses `mode=transcribe`, preserving the spoken language. If Sarvam is unavailable or has no credits, Groq Whisper Large V3 Turbo provides a multilingual fallback. The endpoint accepts browser-recorded WebM audio.
- **Dense retrieval:** `intfloat/multilingual-e5-small` runs locally when the `ml` extra is installed. A deterministic hash encoder is used only in dependency-light offline tests.
- **Sparse retrieval:** local BM25 inverted postings over the identical chunk set, scored only for the routed language and English fallback.
- **Fusion/rerank:** reciprocal-rank fusion followed by `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over ten candidates.
- **Language routing:** separate FAISS indexes avoid scanning irrelevant languages. Same-language candidates are searched and returned first; English remains a bounded fallback when same-language coverage is thin. Marathi/Hindi voice is disambiguated by Sarvam's language output, while the UI provides an explicit language selector for ambiguous Devanagari text.
- **Generation:** the prompt requires the detected language and numbered evidence citations. Cerebras is the only enabled LLM by default (`LLM_FALLBACK_ENABLED=false`).

The raw 1,000-row-per-language ingestion produces 100,170 chunks, all embedded locally in `backend/data/index/embeddings-454a9f6c288561d4.npy`. The losslessly compressed corpus is `backend/data/index/chunks-full.jsonl.gz`; normalized cache vectors use float16 to remain below repository file-size limits. Retrieval uses a cascade: a deterministically balanced 3,000-per-language index (30,000 total) serves the fast path and retains all labelled-relevant passages; the complete 100,170-chunk index is searched only when the primary evidence fails the grounding threshold. Both indexes share one encoder and reranker in memory. This retains the primary index's measured quality and latency while adding broad-corpus coverage without slowing every query.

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

### Ten-language retrieval quality

The production index was evaluated on 50 relevance-labelled MSMARCO-XI validation queries (five per language). These are dataset labels, not hand-written happy-path examples.

| Metric | Measured result |
|---|---:|
| Hit@1 | 66% |
| Hit@3 | 96% |
| Hit@5 | 96% |
| MRR@5 | 0.797 |
| Top-result language precision | 100% |
| Retrieval latency P50 | 87.9 ms |
| Retrieval latency P90 | 117.3 ms |
| Retrieval latency P100 | 379.1 ms |

The cross-encoder is warmed during startup, capped at 256 tokens, and executed in fixed 10×256 batches. Fixed shapes prevent Apple MPS from compiling a new graph for each voice-query length; a local varied-language check measured roughly 98–109 ms after the first cold call instead of the observed 2.5–5.1 second compilation spikes. Sarvam and LLM clients are persistent, and punctuation-insensitive caches make repeated demo questions both faster and credit-safe. “Perfect answers” are not claimed: two translated validation labels were missed at five results, and all generated answers remain subject to the evidence and groundedness checks.

Raw evidence: [per-language Markdown](backend/artifacts/retrieval_quality_10lang.md) · [query-level JSON](backend/artifacts/retrieval_quality_10lang.json)

### Full-index decision benchmark

The complete 100,170-chunk index was also measured on the same 50 labelled queries. Replacing the primary index outright was rejected because a shallow full-index search reduced Hit@5; increasing the rerank budget recovered most quality but made every query slower. The full index is therefore a conditional fallback.

| Index / rerank candidates | Hit@1 | Hit@3 | Hit@5 | MRR@5 | P50 |
|---|---:|---:|---:|---:|---:|
| Balanced 30k / 10 | **66%** | **96%** | **96%** | **0.797** | **87.9 ms** |
| Full 100,170 / 10 | 34% | 68% | 88% | 0.534 | 92.4 ms |
| Full 100,170 / 50 | 36% | 72% | 94% | 0.562 | 400.9 ms |

Full-index evidence: [10-candidate results](backend/artifacts/full-index-mps/retrieval_quality_10lang.md) · [50-candidate results](backend/artifacts/full-index-c50-mps/retrieval_quality_10lang.md)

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

From the **repository root**, ingest the bounded ten-language corpus from `ai4bharat/MSMARCO-XI`. English passages are derived from the paired `English_passages` field rather than a nonexistent `en` configuration:

```bash
./.venv/bin/python -m scripts.ingest_msmarco \
  --languages en hi ta te bn gu mr kn ml pa --limit 1000 --strategy metadata \
  --output backend/data/index/chunks-full.jsonl

./.venv/bin/python -m scripts.balance_corpus \
  --source backend/data/index/chunks-full.jsonl \
  --output backend/data/index/chunks.jsonl --per-language 3000

gzip -9 -c backend/data/index/chunks-full.jsonl \
  > backend/data/index/chunks-full.jsonl.gz
```

The equivalent shortcut is `make ingest`. If your terminal is already inside `backend/`, omit `cd backend` and use `../.venv/bin/python` with `--output data/index/chunks.jsonl`.

Then set `CORPUS_PATH=backend/data/index/chunks.jsonl` when launching from the repository root, or `CORPUS_PATH=data/index/chunks.jsonl` when launching from `backend/`.

Set `FULL_CORPUS_PATH=data/index/chunks-full.jsonl.gz` to enable the full-index fallback. On first use, the retriever creates a content-addressed `.npy` embedding cache; this workspace already contains the completed 100,170-row cache.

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
cd backend
../.venv/bin/python -m scripts.build_multilingual_eval
../.venv/bin/python -m scripts.evaluate_retrieval
cd ../frontend && npm run build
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

The repository contains a backend Dockerfile, a Render blueprint, and Vercel configuration. The image packages the balanced fast path plus the compressed full corpus and both precomputed embedding caches, so the same cascade runs locally and when deployed.

1. Push the final repository to GitHub.
2. Create the Render service from `render.yaml`; add the three API keys as secrets.
3. Import `frontend/` into Vercel; set `NEXT_PUBLIC_API_URL` to the Render HTTPS URL.
4. Restrict backend CORS to the final Vercel hostname.
5. Run live smoke tests across English, Hindi, Tamil, and at least two of the seven additional languages, plus an unsafe/off-topic refusal.
6. Run both live benchmark commands from a stable client and commit the resulting evidence.

No deployment is claimed from this workspace because no GitHub/Render/Vercel credentials or API keys were available.

## Demo runbook

For the highest-leverage 60–90 seconds:

1. Ask a Hindi voice question and let the detected transcript remain visible.
2. Point to Hindi-first retrieved passages and scores.
3. Show the streamed Hindi answer and green groundedness badge.
4. Open the trace link to show per-node inputs, outputs, retries, and latency.
5. Ask an unsafe or unrelated question and show the visible refusal.
6. Open `/health` and show `full_index_enabled`, the primary/full chunk counts, and the configured Cerebras generator.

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
