# 11 · Prompt construction and citations

## Prerequisites and objectives

Complete lesson 07. Budget evidence, serialize untrusted text, and validate source labels.

## How it works

Give each selected passage a stable label for the current request. The prompt builder serializes evidence as data, estimates context length, and retains excerpt and source metadata. The answer validator accepts labels only from this request. Source attribution checks label integrity. Claim entailment requires separate evaluation.

```mermaid
flowchart LR
  R[Ranked chunks] --> P[Budgeted evidence] --> G[Generation] --> V[Validate labels]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/11-prompt-citations/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The source metadata carries page 2. A statement citing an unknown label produces the insufficient response.

## Where to use it

Let support staff verify a claim against the excerpt and source page.

## Exercise

Change 90 to 7 and keep [S99]. Then use [S1] with the wrong value.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Keep provider context limits in mind. The budget counts UTF-8 bytes as a conservative estimate and excludes generation tokens.

## References

- [OWASP LLM prompt injection prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
