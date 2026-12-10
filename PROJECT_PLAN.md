# RAGForge implementation plan

| Milestone | Acceptance criteria | Status |
| --- | --- | --- |
| 1. Repository architecture | Define SDK, API, web, teaching and deployment boundaries | Implemented |
| 2. Foundations | Run offline ingestion, NumPy scoring, BM25 and citation-backed query | Verified |
| 3. SDK and integrations | Validate pluggable stages, bounded parsers, incremental indexing and adapters | Implemented. See the adapter verification matrix in PROGRESS.md |
| 4. Curriculum | 18 lessons with examples, notebooks, exercises, solutions and primary references | Implemented. Every example and notebook was executed |
| 5. Evaluation | Score the judged Atlas dataset and export measured JSON, CSV and a chart | Verified |
| 6. Playground | Test live API workflows, configuration changes, inspection and exports | Verified in Chromium |
| 7. Advanced RAG | Demonstrate controlled retrieval, graph traversal, query transforms and multimodal concepts | Implemented. Live model coverage is listed in PROGRESS.md |
| 8. Delivery | Build documentation and Python artifacts, add CI and Compose | Verified locally where tooling is available |
| 9. Verification | Record checks, limitations and reproducible commands | See [PROGRESS.md](PROGRESS.md) |

`src/ragforge` owns the typed toolkit, CLI and API. `frontend` owns the React playground. `docs/learn` owns the curriculum. `tests` verifies the SDK, CLI and API. The authoring and access boundary for the playground is one trusted local user.

