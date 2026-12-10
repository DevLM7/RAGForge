from ragforge import Chunk, Document, Retrieved
from ragforge.retrieval import OverlapReranker

items = [
    Retrieved(chunk=Chunk.span(Document(source="short", text="Battery."), 0, 8), score=3),
    Retrieved(
        chunk=Chunk.span(Document(source="match", text="Solar battery storage."), 0, 22), score=1
    ),
]
ranked = OverlapReranker().rank("solar battery storage", items)
print([r.chunk.source for r in ranked])
assert ranked[0].chunk.source == "match"
