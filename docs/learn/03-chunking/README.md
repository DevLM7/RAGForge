# 03 · Chunking strategies

## Prerequisites and objectives

Complete lesson 02. Compare character and token windows, separator-aware splits, and embedding-based boundaries.

## How it works

A length L window with overlap O advances by L − O units. Fixed characters use O=0. Token windows count regex word spans. Recursive splitting prefers paragraph, line, sentence, and word boundaries in that order within the allowed window. Semantic splitting scores cosine similarity between adjacent sentence vectors and prefers a boundary when the score drops below a threshold. A hard length ceiling still applies and the short final window ends at the document boundary.

```mermaid
flowchart LR
  D[Text] --> B[Choose boundaries] --> W[Apply overlap] --> C[Chunks with spans]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/03-chunking/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

Each strategy prints different character spans for the same text. The fixed span starts at 0 and ends at 22.

## Where to use it

Short overlap is useful when a manual refers to an entity immediately before a paragraph boundary.

## Exercise

Increase the sliding overlap and predict the next chunk start.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Choose units carefully. A token chunk size counts words in this lesson and will differ from the generator's tokenizer.

## References

- [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
