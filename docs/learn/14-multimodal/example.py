import numpy as np

from ragforge.retrieval import similarity

# Teaching vectors stand in for a shared-space encoder in this offline example.
page_vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
text_query = np.array([0.9, 0.2], dtype=np.float32)
pages = ["weather-chart.png", "ferry-map.png"]
best = pages[int(np.argmax(similarity(page_vectors, text_query)))]
print(best)
assert best == "weather-chart.png"
