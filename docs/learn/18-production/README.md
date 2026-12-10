# 18 · Deployment, caching and monitoring

## Prerequisites and objectives

Complete lesson 13 and understand environment variables. Persist an index, measure wall-clock behavior, and identify production controls.

## How it works

Embedding caches key by text within one model identity. Re-embedding unchanged chunks is wasteful. Track indexing time and query stage latency separately. Compare p50 and p95 under realistic load and budget expected context size before rollout. Store credentials in the environment, use authenticated transport, and verify service health.

```mermaid
flowchart LR
  D[Deploy] --> H[Health check] --> M[Measure stage latency] --> O[Optimize and remeasure]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/18-production/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The first ingest adds one document and the second skips the duplicate. The measured query time depends on the host.

## Where to use it

Use the same process and workload across benchmark runs before changing cache capacity or retrieval settings.

## Exercise

Repeat the query 20 times and compute median and 95th-percentile latency.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Atomic snapshots provide one-writer persistence. Run a single API worker for this workspace and use the deployment guide before providing shared access.

## References

- [FastAPI deployment guide](https://fastapi.tiangolo.com/deployment/)
- [OpenTelemetry concepts](https://opentelemetry.io/docs/concepts/)
