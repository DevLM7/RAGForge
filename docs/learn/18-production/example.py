from time import perf_counter

from ragforge import Document, RAGPipeline

pipe = RAGPipeline()
doc = Document(source="status-guide", text="Check the health endpoint before restarting a service.")
first = pipe.ingest_documents([doc])
second = pipe.ingest_documents([doc])
start = perf_counter()
answer = pipe.query("What should I check before restarting?")
print(
    {
        "added": first.added,
        "skipped": second.skipped,
        "query_ms": round((perf_counter() - start) * 1000, 3),
        "sources": len(answer.sources),
    }
)
assert first.added == second.skipped == 1
