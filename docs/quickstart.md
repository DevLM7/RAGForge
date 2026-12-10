# Quickstart

Create a Python 3.10+ virtual environment in the repository. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh.

```sh
python -m venv .venv
python -m pip install -e ".[api,parsers]"
ragforge init
ragforge ingest examples/documents
ragforge query "How much charge is reserved for emergency lighting?"
ragforge documents
```

Activate before installing. The example returns the 30 percent reserve with a source label. The implicit `ragforge.yaml` file stores settings and points to `ragforge-index.json`. For a different configuration, place `--config path/to/project.yaml` before the command. To remove a source-page, pass its identifier to `ragforge delete`.

To use a neural encoder locally, install the ML extra and select the Sentence Transformers provider. The first run downloads model files. Cached weights can be used offline with `HF_HUB_OFFLINE=1`. See the [provider guide](integrations.md).

For the playground, run `ragforge serve` and run `npm ci`, then `npm run dev`, inside `frontend`. Use [localhost port 5173](http://127.0.0.1:5173). Load the Atlas demo, choose a question in Query Playground, and open the labeled source under the answer. Apply pipeline settings before downloading an export.

![The dashboard after loading Atlas](assets/workspace.png)
