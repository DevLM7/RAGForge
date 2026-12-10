# 07 · A basic RAG pipeline

## Prerequisites and objectives

Complete lessons 01–06. Construct, persist, and query a replaceable pipeline from a configuration.

## How it works

Index-time work normalizes, splits, embeds and stores documents. Query-time work embeds a query, ranks passages, builds a budgeted prompt, and checks that source labels in the answer are valid. The snapshot stores a schema version and a signature so the toolkit can reject an incompatible configuration.

```mermaid
flowchart LR
  D[Documents] --> I[Index]; Q[Query] --> R[Retriever]; I --> R --> P[Prompt] --> A[Answer]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/07-basic-pipeline/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The reopened pipeline quotes the source and returns its citation without re-ingesting the document.

## Where to use it

Reuse a validated configuration and its snapshot in a local batch application.

## Exercise

Delete the document and reopen the pipeline again.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

One process should write a snapshot. Keep the store path separate when experimenting with differently configured indexes.

## References

- [Lewis et al., RAG](https://arxiv.org/abs/2005.11401)
- [Pydantic models](https://docs.pydantic.dev/latest/concepts/models/)
