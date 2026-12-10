# 10 · Cross-encoder reranking

## Prerequisites and objectives

Complete lesson 08. Separate candidate retrieval from candidate reranking.

## How it works

A bi-encoder can cache document embeddings and score each query efficiently. A cross-encoder processes the query and document jointly and assigns a relevance score. Its latency scales with the number of pairs. This example uses the cheaper fraction of distinct query words found in a chunk.

```mermaid
flowchart LR
  Q[Query] --> R[Candidate retrieval] --> X[Pairwise scorer] --> K[Top K]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/10-reranking/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The match candidate moves above short because it covers all query terms.

## Where to use it

Apply a neural reranker to the top 20 candidates from a large index before choosing four passages for the prompt.

## Exercise

Set the pipeline to a neural reranker and measure latency separately.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

A reranker cannot recover documents omitted from the candidate list. Check candidate recall first.

## References

- [Sentence Transformers retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
