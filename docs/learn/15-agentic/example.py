from ragforge import Document, RAGPipeline
from ragforge.advanced import controlled_search
from ragforge.retrieval import BM25, HybridRetriever

pipe = RAGPipeline()
pipe.ingest_documents([Document(source="policy", text="Tools are loaned for seven days.")])
search = HybridRetriever(pipe.store, pipe.embedder, BM25(pipe.chunks), pipe.config.retrieval)
print(controlled_search("tools", search)[0].chunk.source)
assert controlled_search("tools", search, decide=lambda _: "abstain") == []
