# RAGForge implementation report

## Implemented

- Python SDK and CLI with validated YAML/JSON configuration, bounded document parsing, incremental snapshots, five chunking strategies, and provider-independent generation.
- NumPy scoring, BM25, reciprocal rank fusion, metadata filters, source provenance, and optional FAISS, Chroma, Qdrant, Sentence Transformers and cross-encoder adapters.
- React, TypeScript and Tailwind playground with FastAPI, a React Flow pipeline builder, a chunking lab, PCA embedding projection, retrieval inspection, cited queries, evaluation, pipeline comparisons and exports.
- Eighteen progressive lessons with executable Python, Jupyter notebooks, Mermaid diagrams and separate solutions. Advanced topics include controlled retrieval, query transformations, graph traversal and image-text search.
- Original CC0 Atlas corpus, judged retrieval and answer proxies, real benchmark exports, MkDocs site, GitHub Actions, and Compose deployment.

## Repository map

| Path | Contents |
| --- | --- |
| `src/ragforge/` | SDK, provider contracts, adapters, evaluation, API and CLI |
| `configs/`, `examples/` | Offline and semantic configurations, documents and generation example |
| `frontend/` | React workspace, React Flow builder, and browser tests |
| `docs/learn/` | Eighteen lessons, examples, notebooks and exercise solutions |
| `docs/assets/` | Screenshots captured in Chromium and recorded benchmark outputs |
| `tests/`, `scripts/` | Offline tests and lesson runner |
| `.github/workflows/`, `compose.yaml` | CI and Compose deployment |

## Installation

Create and activate a Python 3.10+ virtual environment, then run:

```sh
python -m pip install -e ".[api,parsers]"
ragforge init
ragforge ingest examples/documents
ragforge query "How much charge is reserved for emergency lighting?"
```

Start `ragforge serve` for the API. For the UI, run `npm ci` and `npm run dev` in `frontend` using Node.js 22. The offline workflow uses the NumPy hash baseline and extractive mock. The semantic workflow uses local Sentence Transformers weights.

## Verification

- 38 Python tests passed on Windows with Python 3.11. The suite covers parsers, algorithms, configuration, persistence, HTTP generation contracts, and API workflows. The exported Python program was executed against a test document.
- Exercised actual FAISS and Qdrant indexing, metadata filtering and deletion. Chroma’s Windows HTTP path was verified with a client fixture after reproducing a native indexing crash in the upstream library. CI includes a separate Linux job for local Chroma and the other adapter tests.
- Cached and verified MiniLM model weights, then retrieved the relevant ferry document first for a paraphrased question using local dense search with Hugging Face offline mode enabled.
- All three Playwright scenarios passed against the compiled app and a real local FastAPI service. Dashboard and query screenshots come from these checks.
- Executed all 18 lesson programs and their Jupyter notebook cells.
- Built MkDocs with strict checks and checked the research references and external documentation links.
- Built and checked the wheel and source distribution. Installed the wheel into an isolated import target and queried its bundled corpus.
- Ingested a real public HTTPS page from the Python documentation and retrieved cited evidence.
- Validated `compose.yaml` against the official Compose specification schema. This workstation has no Docker engine.

## Benchmark

The Atlas dataset has six original documents and twelve judged queries. Eleven configurations ran for three repetitions each at K=3. All runs used mock generation. The small corpus is a regression fixture. Timing and allocation figures describe this host and workload.

| Configuration | nDCG@3 | Recall@3 | Retrieval latency |
| --- | ---: | ---: | ---: |
| Recursive hybrid, MiniLM | 0.95 | 0.96 | 26.25 ms |
| Recursive hybrid, 128 hash dimensions | 0.83 | 0.83 | 0.74 ms |
| Recursive hybrid, 384 hash dimensions | 0.78 | 0.79 | 0.72 ms |

[Methodology](docs/evaluation.md) · [JSON](docs/assets/atlas-benchmark.json) · [CSV](docs/assets/atlas-benchmark.csv) · [Chart](docs/assets/atlas-ndcg.svg)

## Deployment and remaining verification

- Generation transport behavior and cited answers were verified with deterministic provider fixtures. The advanced graph examples teach bounded local traversal.
- The Chroma server, live cross-encoder, hosted generation, Ollama, OCR and CLIP require their respective services, models or executables for live end-to-end validation. Qdrant uses in-process local mode. Remote clustering, account isolation, parser isolation and production resource limits depend on the deploying application.
- The playground persists preprocessed text. Re-upload source files when an experiment needs text previously stripped during cleaning.
- The Git repository and package artifacts are local and ready for review before publishing.

