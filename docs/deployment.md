# Deployment

## Public playground

GitHub Pages serves the React playground and the Python runtime. Visitors can create named RAG workspaces, upload TXT, Markdown, PDF, CSV, JSON, DOCX, and HTML files, and ask questions with citations. The browser retrieves passages using the workspace index and uses TinyRoBERTa SQuAD2 to select a cited answer span or abstain. The first model answer downloads the quantized weights and inference runtime. The reader is the [ONNX conversion](https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/tree/7c9f69b7e6228375169a4553bcfa6639152e3a69) of [deepset’s TinyRoBERTa SQuAD2](https://huggingface.co/deepset/tinyroberta-squad2), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PDFs need a text layer. New browser workspaces allow up to 200 pages per PDF by default. Adjust the page limit in **Settings**.

Each RAG's parsed documents, configuration, and chats are saved in IndexedDB on the current browser and device. When a RAG reopens, it rebuilds the index from its saved documents and configuration. The hosted playground sends no documents or chats to a backend. Open **Atlas demo** in the main navigation to explore a read-only workspace with the Atlas corpus.

The GitHub Pages workflow builds the browser variant on changes to `main` and publishes it with the bundled Python source. Before sending a question, the browser checks for a newer release and preserves the draft if it reloads. **Learning modules** loads the 18 lessons and their downloads as site assets, independently of the Python runtime.

## Local Compose

```sh
docker compose config
docker compose up --build
```

Browse to [local port 8080](http://127.0.0.1:8080). Nginx serves the compiled frontend and proxies API traffic to the unexposed backend. The non-root backend uses one ASGI worker and stores the workspace on the `ragforge-data` volume. Back up that volume to preserve documents and pipeline settings. Treat it as confidential.

Copy `.env.example` to `.env` for Compose when setting provider keys. To install optional Python extras in the backend image, set `RAGFORGE_EXTRAS=api,parsers,ml` and rebuild. A local model server may need to listen on a container-accessible host interface. The stock image includes text parsers. Add Tesseract and its language data for OCR.

## Development without Docker

Run `ragforge serve` from the repo on port 8000. Run `npm run dev` inside `frontend`. The API health URL is `/api/health`. A failed startup usually indicates a corrupt or incompatible persisted configuration, missing dependencies, or an unavailable port. The FastAPI schema is served on the backend at `/api/docs`.

## Operational boundaries

The playground is for a trusted local user. Use a separate authenticated reverse proxy and TLS for private remote access, protect the workspace and all endpoints, configure allowed hosts, and apply request/concurrency limits. Run a separate workspace and credentials per isolation boundary. Worker processes need parser isolation for documents from untrusted external users. Tune PDF, DOCX, embedding and memory budgets to your deployment before increasing access.

Leave URL ingestion off unless needed. Enable it with `RAGFORGE_ALLOW_URLS=1` and set `RAGFORGE_URL_HOSTS` to exact approved hostnames. Use network egress restrictions as defense in depth. Provider endpoints are operator configuration and can send selected document content to external services.

Measure startup and indexing separately from query latency. Monitor `/api/health`, filesystem capacity, request counts, status codes, and service-side latency histograms. Avoid collecting prompt or document text in logs. Standard SDK and playground tests use offline providers and fixtures. [FastAPI deployment](https://fastapi.tiangolo.com/deployment/)
