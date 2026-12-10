# 06 · Vector storage and indexing

## Prerequisites and objectives

Complete lesson 05. Store chunks and search with metadata filters.

## How it works

An exact flat scan computes one comparison per candidate row, with time on the order of N × d and memory on the order of N × d. Metadata filters can reduce the candidate count. Approximate nearest-neighbor indexes trade recall and build cost for query latency. The SDK's optional indexes share a portable snapshot and one embedding space.

| Index | Search behavior | Latency and memory tradeoff |
| --- | --- | --- |
| NumPy | Exact flat scan, including exact metadata filtering | Minimal dependencies. Query work grows with the number of matching vectors. |
| FAISS Flat | Exact CPU search at the configured metric | Compiled kernels can reduce scan overhead. The adapter keeps a copy of each vector for filtering and snapshots. |
| Chroma | Approximate HNSW with ID-based prefiltering. Use the HTTP client on Windows. | A graph adds memory and build work. Compare recall to a flat scan when choosing a candidate budget. |
| Qdrant local | In-process search with point-ID filtering | Useful for validating the API contract without a server. Remote performance also depends on network and index tuning. |

To compare backends, hold embeddings, metadata filters and K fixed. Use the NumPy ranking as an exact reference and measure overlap as well as wall-clock latency. The Atlas report compares chunking and retrieval settings on the NumPy backend.

```mermaid
flowchart LR
  C[Chunk identifiers] --> I[Vector index] --> F[Filter candidates] --> R[Rank]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/06-vector-stores/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The filter returns `['b']` even though source a is more similar to the query.

## Where to use it

Restrict a scientific search to a collection or domain before ranking.

## Exercise

Swap the vector backend using the SDK factory and repeat the filtered query.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Load a new snapshot if the index signature differs and inspect the selected distance convention when comparing store results.

## References

- [FAISS documentation](https://faiss.ai/)
- [Qdrant documentation](https://qdrant.tech/documentation/)
- [Chroma documentation](https://docs.trychroma.com/)
