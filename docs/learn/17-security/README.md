# 17 · Security, privacy, and prompt injection defense

## Prerequisites and objectives

Complete lessons 02, 11 and 15. Apply defensive controls to data ingestion, context assembly and access.

## How it works

File bounds and safe filenames constrain resource consumption and path access. The URL loader requires HTTPS, validates public addresses, pins the connection and disables redirects. Prompts separate evidence data from instructions, and generation receives no tool interface. Deploy with authenticated access, parser resource isolation, outbound controls, and dataset ownership policies appropriate to your environment.

```mermaid
flowchart LR
  U[Untrusted input] --> V[Validate and bound] --> P[Parse as data] --> E[Label evidence] --> G[Tool-free generation]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/17-security/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The HTML parser extracts the visible notice. URL ingestion raises a configuration error without making a network request.

## Where to use it

Accept employee-provided documents in a local assistant with restricted parsing and source-aware access.

## Exercise

Store two documents with different topic values and verify exact metadata filtering.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Prompt isolation lowers risk and cannot enforce entailment or access controls. Consider the provider's data policy before sending document excerpts off-host.

## References

- [OWASP LLM defenses](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [OWASP SSRF prevention](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)
