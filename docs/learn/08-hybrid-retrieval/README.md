# 08 · Sparse, dense, and hybrid retrieval

## Prerequisites and objectives

Complete lesson 06. Calculate BM25 intuitively and combine ranking signals with reciprocal rank fusion.

## How it works

BM25 uses term frequency f and length L. Its term contribution is IDF × f(k₁+1)/(f+k₁(1−b+bL/avgL)). The IDF here is log(1+(N−df+0.5)/(df+0.5)). Dense retrieval compares embeddings. Reciprocal rank fusion sums 1/(c+rank) over lists, so score scales remain independent.

```mermaid
flowchart LR
  Q[Query] --> S[BM25]; Q --> D[Dense]; S --> F[RRF]; D --> F --> R[Ranked chunks]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/08-hybrid-retrieval/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

All methods rank the power document first. Only hybrid includes an RRF score.

## Where to use it

Combine exact identifiers with semantic search for support tickets and technical catalogs.

## Exercise

Try replacing the query phrase with a paraphrase and compare the results.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Keep corpus size and chunk strategy fixed when isolating the effect of a ranking method.

## References

- [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906)
- [Reciprocal rank fusion paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
- [Introduction to Information Retrieval, section 11.4.3](https://nlp.stanford.edu/IR-book/pdf/irbookprint.pdf#page=257)
