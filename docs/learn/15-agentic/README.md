# 15 · Controlled agentic RAG

## Prerequisites and objectives

Complete lessons 08 and 11. Implement a bounded retrieve-or-abstain controller.

## How it works

A controller may choose whether to retrieve and how many passages to request. Make the action set explicit, validate choices outside the generator, and limit action count and scope. This module accepts one decision and exposes a read-only retriever. Retrieved text has no access to controller actions.

```mermaid
flowchart LR
  Q[Question] --> D[Validate decision]; D --> R[One local retrieval]; D --> A[Abstain]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/15-agentic/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The default decision searches the local corpus and returns policy. An abstain decision returns no retrieval results.

## Where to use it

An assistant can skip document retrieval for a greeting and inspect policies for a product question.

## Exercise

Test validation with an unknown action name such as `summarize`.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Decisions from a model or user must pass the same validation before the retriever runs.

## References

- [ReAct paper](https://arxiv.org/abs/2210.03629)
