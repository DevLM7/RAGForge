# 01 · Introduction to RAG

## Prerequisites and objectives

Know basic Python functions. Trace a question through search, evidence selection, and answer generation.

## How it works

A language model estimates a distribution over continuations using learned parameters. It can generate fluent text about facts that have changed since training. RAG selects evidence at inference time and passes it to the generator. One view is to approximate the answer distribution by summing over the K documents with the largest retrieval weights. This project instead concatenates selected passages into one context so every source can carry a label.

```mermaid
flowchart LR
  Q[Question] --> R[Retrieve] --> E[Label evidence] --> A[Cited answer]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/01-introduction/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The mock quotes “A dragonfly has six legs.” and includes [S1].

## Where to use it

A help center can attach a current return policy to a question while retaining a citation to the policy.

## Exercise

Query a new empty pipeline and explain the result.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

If you see no citation, check that ingestion created a chunk and the question shares enough vocabulary with the source when using the offline hash embedder.

## References

- [Lewis et al., Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
