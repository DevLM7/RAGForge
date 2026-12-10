# 04 · Embeddings and vector representations

## Prerequisites and objectives

Know Python arrays and elementary linear algebra. Build deterministic feature vectors and understand where learned semantic embeddings help.

## How it works

Feature hashing sends a token t to coordinate h(t) mod d with a deterministic sign. Keeping adjacent token pairs retains some local order. Normalize each nonzero vector to unit L2 norm. This baseline groups texts with shared features. A learned encoder groups texts using patterns learned from training and may retrieve paraphrases with little word overlap. The model and preprocessing determine the vector space.

```mermaid
flowchart LR
  T[Tokenize] --> H[Hash or encode] --> N[Normalize] --> V[Vector]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/04-embeddings/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The vector matrix has shape (3, 384), and the duplicate sentence has a dot score of 1.

## Where to use it

Use the hash baseline in offline tests and a locally installed neural encoder for semantic search.

## Exercise

Compare `rail timetable` and `train schedule` under hash features and MiniLM.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Rebuild an index after changing the embedding model. Equal dimensions do not make the spaces compatible.

## References

- [Sentence-BERT paper](https://arxiv.org/abs/1908.10084)
- [Sentence Transformers usage](https://sbert.net/docs/sentence_transformer/usage/usage.html)
