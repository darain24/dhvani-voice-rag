---
status: resolved
trigger: "UI suggestion returns insufficient context and reports approximately 1200 ms latency"
created: 2026-08-19
updated: 2026-08-19
---

## Symptoms

- Expected: suggested questions return grounded answers quickly.
- Actual: the vaccine suggestion returned an insufficient-context answer marked as passed; total latency was about 1200 ms.
- Reproduction: select “How do vaccines train the immune system?” in the UI and submit it.

## Evidence

- The vaccine query retrieved unrelated passages; its best reranker score was 0.022, while weak lexical overlap allowed generation.
- A reproduced request took 1196 ms: 263 ms retrieval and 914 ms generation/provider routing.
- Explicit Groq routing reduced warm requests to 429–492 ms before further optimization.

## Resolution

- root_cause: UI prompts were not verified against the balanced corpus; sparse-only grounding admitted irrelevant context; the exhausted Cerebras provider was attempted before Groq; model and network initialization were charged to user requests.
- fix: Replaced suggestions with dataset-grounded multilingual queries, added a semantic floor to sparse grounding, made Groq primary, limited generation to three passages and 400 tokens, reused HTTP connections, cached retrieval/answers, and warmed all visible suggestions at startup.
- verification: All three English suggestions returned grounded Groq answers in 311–453 ms total, with retrieval at 0.04–1.13 ms. The unsupported vaccine query is blocked before generation. Backend lint, 67 tests, frontend production build, and diff checks pass.
- files_changed: backend/app/{config,guardrails,main,pipeline,providers,retrieval}.py, backend/tests/test_guardrails.py, frontend/app/page.tsx, .env.example, backend/.env
