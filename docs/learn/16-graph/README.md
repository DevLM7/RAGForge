# 16 · Graph retrieval and GraphRAG

## Prerequisites and objectives

Complete lesson 08 and know basic sets. Expand from known entities to linked sources with bounded breadth-first search.

## How it works

Graph retrieval stores links between entities and source passages. Breadth-first search visits nodes in increasing hop distance. A hop limit controls fan-out. Global GraphRAG also summarizes communities of related entities. This lesson shows local traversal over explicit labels, which avoids requiring an entity extraction model.

```mermaid
flowchart LR
  E[Seed entity] --> G[Traverse links] --> S[Source nodes] --> P[Evidence pool]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/16-graph/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The manual is one hop from solar. The inspection report is three hops away through the battery entity.

## Where to use it

Find inspection and maintenance records that share equipment identifiers.

## Exercise

Reduce traversal depth to two and explain which evidence disappears.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Keep entity IDs separate from document IDs. Resolve aliases at ingestion to avoid fragmenting the graph.

## References

- [From local to global GraphRAG](https://arxiv.org/abs/2404.16130)
- [GraphRAG documentation](https://microsoft.github.io/graphrag/)
