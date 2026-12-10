# RAGForge implementation plan

| Milestone | Acceptance criteria | Status |
| --- | --- | --- |
| 1. Repository architecture | Python package, frontend, curriculum and deployment boundaries documented | In progress |
| 2. Foundations | NumPy similarity, chunking and offline query verified | Pending |
| 3. SDK and integrations | Typed pluggable components, bounded loaders, persistence and optional adapters | Pending |
| 4. Curriculum | Eighteen lessons with independently executable examples and notebooks | Pending |
| 5. Evaluation | Judged original corpus, metrics, repeatable benchmark and exports | Pending |
| 6. Playground | Real API-backed React workflows and executable configuration exports | Pending |
| 7. Advanced RAG | Query transformations, conversation, multimodal and graph demonstrations | Pending |
| 8. Delivery | Documentation, automated checks and Docker examples | Pending |
| 9. Verification | Clean installation, actual measurements and known limitations recorded | Pending |

`src/ragforge` owns the toolkit and API. It has a NumPy reference path and imports optional integrations only when selected. `frontend` owns the playground. `docs/learn` owns each lesson and exercise. `tests` verifies the SDK, CLI and API. The playground is a single trusted-user deployment.

