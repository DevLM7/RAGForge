# Architecture

```mermaid
flowchart TD
    Bytes[Source bytes] --> Loader[Loader]
    Loader --> Doc[Document text and metadata]
    Doc --> Prep[Preprocess]
    Prep --> Chunk[Chunk spans]
    Chunk --> Dense[Vector search]
    Chunk --> BM25[Sparse search]
    Query[Question plus approved filter] --> Dense
    Query --> BM25
    Dense --> RRF[Rank fusion]
    BM25 --> RRF
    RRF --> Rank[Optional reranker]
    Rank --> Prompt[Evidence labels and context budget]
    Prompt --> Gen[Tool-free generator]
    Gen --> Verify[Validate cited labels]
```

The typed SDK lives in `src/ragforge`. The API calls the same SDK as the CLI, while the React playground sends same-origin requests through the Vite or Nginx proxy. Every playground result comes from the active process or a purpose-built benchmark index.

The NumPy path computes exact vector distance. BM25 calculates corpus document frequencies and per-chunk term counts. Hybrid retrieval uses reciprocal rank fusion over the candidate results. Embeddings are cached and unchanged chunks can keep their vectors during an SDK ingestion update.

A document ID identifies the source and page. Content hashing detects identical normalized documents. Chunk IDs include the document content hash and character span. The SDK's JSON snapshot stores vectors, documents, provenance and an index signature. The playground stores its document corpus and active configuration, rebuilding vectors during startup. Use one writer per persistent workspace.

Access, configuration and secrets remain outside the generation provider contract. The SDK can validate source labels syntactically. Assess entailment and unsupported claims with an appropriate judge or human review.
