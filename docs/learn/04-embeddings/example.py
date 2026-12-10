import numpy as np

from ragforge.embeddings import HashEmbedder

embedder = HashEmbedder(384)
vectors = embedder.encode(["solar battery", "solar battery", "rail timetable"])
print(vectors.shape)
print(np.round(vectors @ vectors[0], 3))
assert np.array_equal(vectors[0], vectors[1])
