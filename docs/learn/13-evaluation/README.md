# 13 · RAG evaluation and benchmarking

## Prerequisites and objectives

Complete lesson 08 and know basic fractions. Distinguish ranking metrics, runtime measurements and answer-quality proxies.

## How it works

Precision@K divides relevant retrieved sources by K. Recall@K divides by the number of relevant sources. Reciprocal rank is 1 divided by the position of the first relevant source. nDCG discounts gain 2^grade−1 by log₂(rank+1), then divides by the best possible gain. Query-level means summarize quality. Benchmark timings vary by machine and tracing uses a separate allocation pass.

```mermaid
flowchart LR
  J[Judgments] --> M[Metrics]; R[Ranked results] --> M --> B[Measured comparison]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/13-evaluation/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

Precision is 2/3, recall is 1, MRR is 0.5 and nDCG is below 1 because the most relevant result ranks second.

## Where to use it

Use labeled regression questions to detect retrieval drift after a chunking or encoder change.

## Exercise

Move the two relevant documents to the front and recompute all metrics.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Reference term coverage and evidence term overlap are lexical proxies. Calibrate and report a judge separately if you need semantic judgments.

## References

- [BEIR benchmark](https://arxiv.org/abs/2104.08663)
- [RAGAS paper](https://arxiv.org/abs/2309.15217)
