import numpy as np

from ragforge.retrieval import similarity

matrix = np.array([[1, 0], [3, 0], [0, 1]], dtype=np.float32)
query = np.array([1, 0], dtype=np.float32)
print("cosine", similarity(matrix, query, "cosine"))
print("dot", similarity(matrix, query, "dot"))
print("negative distance", similarity(matrix, query, "euclidean"))
assert np.allclose(similarity(matrix, query, "dot"), [1, 3, 0])
