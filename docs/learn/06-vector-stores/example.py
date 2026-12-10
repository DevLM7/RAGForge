import numpy as np

from ragforge import Chunk, Document
from ragforge.retrieval import NumpyStore

a = Chunk.span(Document(source="a", text="solar", metadata={"topic": "energy"}), 0, 5)
b = Chunk.span(Document(source="b", text="rail", metadata={"topic": "transit"}), 0, 4)
store = NumpyStore()
store.replace([a, b], np.eye(2, dtype=np.float32))
matches = store.search(np.array([0.8, 0.6], dtype=np.float32), 2, {"topic": "transit"})
print([match.chunk.source for match in matches])
assert matches[0].chunk.source == "b"
