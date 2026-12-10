# Contributing

Set up a virtual environment and install the development extras.

```sh
python -m pip install -e ".[api,parsers,dev,docs,notebooks]"
ruff check src tests docs/learn examples scripts
ruff format --check src tests docs/learn examples scripts
mypy src/ragforge
python -m pytest
python scripts/check_lessons.py --notebooks
mkdocs build --strict
```

For frontend changes, install Node.js 22 and run `npm ci`, `npm run build`, `npx playwright install chromium` and `npm test` from `frontend`. Activate the same Python environment before running the browser tests. They start temporary local services.

Keep examples executable without cloud credentials, preserve data provenance, and identify dependencies for optional integrations. Add deterministic regression coverage for behavior changes. Include the benchmark configuration and actual results when making performance claims. See [community standards](CODE_OF_CONDUCT.md) and [security reporting](SECURITY.md).
