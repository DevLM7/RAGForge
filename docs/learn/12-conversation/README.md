# 12 · Conversational RAG

## Prerequisites and objectives

Complete lesson 11. Use bounded history to resolve a short follow-up.

## How it works

A follow-up like “What capacity?” loses its subject as a standalone query. The reference pipeline adds the preceding question for short queries and supplies recent history to generation within the remaining prompt budget. Reserve independent context for new evidence and handle history as user data.

```mermaid
flowchart LR
  H[Previous question] --> V[Construct search query]; Q[Follow-up] --> V --> R[Retrieve current evidence]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/12-conversation/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

A short follow-up retrieves the microgrid document and cites it.

## Where to use it

A technical assistant can reference the service discussed in the previous turn.

## Exercise

Disable conversation history and compare the retrieved ranking on two battery documents.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Keep history scoped to a conversation and apply retention limits before storing it in a deployed service.

## References

- [Qu et al., Open-Retrieval Conversational Question Answering](https://arxiv.org/abs/2005.11364)
