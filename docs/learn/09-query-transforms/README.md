# 09 · Query transformations and HyDE

## Prerequisites and objectives

Complete lesson 08. Generate bounded query variants and fuse retrieved evidence.

## How it works

Rewrite a query when intent is implied, expand with domain synonyms, or split independent subquestions. HyDE embeds a hypothetical answer as a search probe. Keep the original query, then fuse rankings to hedge against a bad transformation. Restrict the hypothetical text to retrieval input and cite only indexed sources.

```mermaid
flowchart LR
  Q[Question] --> V[Variants]; V --> R[Retrieve each]; R --> F[Fuse indexed evidence]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/09-query-transforms/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The example prints the original, a rewrite, expansion, two subqueries and a hypothetical passage. The fixed hypothetical text stands in for a separate model call.

## Where to use it

Improve search across synonym-heavy policies or questions covering multiple topics.

## Exercise

Wrap a hybrid retriever with `MultiQueryRetriever` and measure recall before and after expansion.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Measure query latency as well as recall. Sending eight alternatives can multiply search and embedding work.

## References

- [Gao et al., HyDE](https://arxiv.org/abs/2212.10496)
