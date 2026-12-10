# SDK reference

| Contract | Primary methods | Reference implementations |
| --- | --- | --- |
| DocumentLoader | `load(source)` | FileLoader |
| Preprocessor | `__call__(document)` | clean, identity |
| Chunker | `split(document)` | TextChunker |
| Embedder | `identity`, `encode(texts)` | HashEmbedder, SentenceEmbedder, HTTPEmbedder, CachedEmbedder |
| VectorStore | `replace(chunks, vectors)`, `search(vector, k, metadata)` | NumpyStore, IndexedStore |
| Retriever | `retrieve(query, k, metadata)` | HybridRetriever, MultiQueryRetriever |
| Reranker | `rank(query, results)` | OverlapReranker, CrossEncoderReranker |
| PromptBuilder | `build(question, ranked, history)` | EvidencePrompt |
| Generator | `generate(system, prompt, sources)` | MockGenerator, HTTPGenerator |
| StreamingGenerator | `stream(system, prompt, sources)` | MockGenerator, HTTPGenerator |
| Pipeline | `query(question, metadata, history)` | RAGPipeline |
| EvaluationMetric | `__call__(ranking, relevance, k)` | precision, recall, reciprocal rank and nDCG functions |

```python
from ragforge import Document, PipelineConfig, RAGPipeline
from ragforge.chunking import TextChunker
from ragforge.embeddings import HashEmbedder
from ragforge.generation import MockGenerator
from ragforge.retrieval import NumpyStore

config = PipelineConfig()
embedder = HashEmbedder(256)
pipeline = RAGPipeline(
    config,
    chunker=TextChunker(config.chunking, embedder),
    embedder=embedder,
    store=NumpyStore("cosine"),
    generator=MockGenerator(),
)
pipeline.ingest_documents([
    Document(source="manual", text="The filter is replaced every six months.",
             metadata={"topic": "maintenance"})
])
answer = pipeline.query("When should the filter be replaced?", metadata={"topic": "maintenance"})
print(answer.model_dump_json(indent=2))
```

`Document`, `Chunk`, `Retrieved`, `Citation`, `Turn`, `IngestReport`, `Response` and `PipelineConfig` are validated Pydantic models. `PipelineConfig.load()` and `.save()` accept YAML and JSON. A relative index path is resolved relative to the config by `RAGPipeline.from_config()`. Injected custom stages should use a distinct snapshot path when their behavior changes.

Lower-level generation adapters can stream raw deltas. `RAGPipeline.query_stream()` consumes provider deltas and releases a complete response after checking citations. Use the normal `query()` method for provider-reported usage when available.

Open [the API schema](http://127.0.0.1:8000/api/docs) with the development server running. Workspace routes expect `X-RAGForge-Client: playground`. Uploads use `application/octet-stream` with a plain filename in the `name` query parameter.
