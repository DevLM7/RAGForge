# Deployment

## Public Atlas demo

GitHub Pages serves the React playground. The demo runs the Python pipeline in a browser worker and indexes the six bundled Atlas documents when it opens. Visitors can ask questions, inspect citations, explore the labs, and compare retrieval methods. The public workspace uses a fixed offline pipeline and does not accept uploads, remote URLs, or shared configuration edits. It needs no provider API keys.

The GitHub Pages workflow builds the browser variant on changes to `main` and publishes it with the bundled Python source and lessons.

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
