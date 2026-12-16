# RAGForge

RAGForge is a local-first toolkit and curriculum for building retrieval-augmented generation from first principles. It pairs a NumPy and Python reference implementation with a typed SDK, an interactive playground, and reproducible evaluation. It is designed for learners implementing their first retriever and developers comparing retrieval and generation choices.

```mermaid
flowchart LR
    A[Documents or approved URLs] --> B[Parse and preprocess]
    B --> C[Chunk with provenance]
    C --> D[Dense vector index]
    C --> E[BM25 index]
    Q[Question] --> F[Retrieve and fuse]
    D --> F
    E --> F
    F --> G[Rerank and budget evidence]
    G --> H[Generate and validate citations]
    H --> I[Answer with auditable sources]
```

## Run locally

Use Python 3.10 or newer. The offline mock is extractive and the default hash embedding uses lexical features. This workflow uses no API credentials.

The distribution name is `ragforge-toolkit`. The Python import and CLI command are both `ragforge`.

```sh
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate.ps1
# macOS, Linux, or WSL instead
# source .venv/bin/activate

python -m pip install -e ".[api,parsers]"
ragforge init
ragforge ingest examples/documents
ragforge query "How much charge is reserved for emergency lighting?"
ragforge doctor
```

The query prints the matching passage, an [S1] label, and its source. To run local **semantic** retrieval, install `python -m pip install -e ".[ml]"`, then use the configuration below. The first run downloads MiniLM weights.

```sh
ragforge --config configs/semantic.yaml doctor
```

```python
from ragforge import RAGPipeline

pipeline = RAGPipeline.from_config("configs/semantic.yaml")
pipeline.ingest("examples/documents")
result = pipeline.query("What fraction of the battery is held in reserve?")
print(result.answer, result.sources)
```

You can also compose stages directly with `RAGPipeline(config, loader=..., embedder=..., store=..., generator=...)`. Use `pipeline.retrieve(question, metadata={"topic": "energy"})` for results with component scores. See the [SDK reference](docs/api.md) and [integration guide](docs/integrations.md).

## Playground

Open the [public RAGForge playground](https://devlm7.github.io/RAGForge/) to create a RAG, upload your documents, and start chats with cited answers. Each RAG saves its documents, pipeline settings, and chats in your browser on that device. You can also explore the separate Atlas demo.

Use Node.js 22. In one terminal run `ragforge serve`. In another terminal, run:

```sh
cd frontend
npm ci
npm run dev
```

Open [the local playground](http://127.0.0.1:5173), then select **Load Atlas demo** or upload documents. Inspect retrieved passages, tune a React Flow pipeline, project embeddings, evaluate against judgments, compare pipelines, and export Python or YAML. The workspace persists locally in `.ragforge/workspace.json` with the CLI server.

![RAGForge dashboard with the Atlas demonstration corpus indexed](docs/assets/workspace.png)

![Query response with its source citation and retrieval scores](docs/assets/query.png)

## Learning roadmap

| Lessons | Concepts |
| --- | --- |
| 01–07 | RAG, parsers, chunking, embeddings, similarity, storage, and the first pipeline |
| 08–13 | Hybrid search, query transforms, reranking, prompts, conversational retrieval, and evaluation |
| 14–18 | Multimodal retrieval, controlled agents, graph search, security, and deployment |

Each lesson includes a walkthrough, a Mermaid diagram, a runnable example, a notebook, and an exercise with a separate solution. Open the [curriculum](docs/learn/index.md) or build the [documentation site](docs/index.md).

```sh
python -m pip install -e ".[docs]"
mkdocs serve
```

## Evaluate and benchmark

```sh
ragforge evaluate --output evaluation.json --output evaluation.csv
ragforge benchmark --repeats 3 --output benchmark.json --output benchmark.csv --chart ndcg.svg
```

The Atlas dataset contains six original fictional documents and twelve judged questions, including paraphrases. The harness measures retrieval effectiveness, indexing and query latency, and Python allocations. Answer term coverage and evidence overlap are lexical proxies. The optional judge interface reports separate semantic rubric scores. [Methodology and measured results](docs/evaluation.md)

## Deployment and troubleshooting

- For a local Compose deployment, run `docker compose up --build` and open [port 8080](http://127.0.0.1:8080). The backend has a health check and the Compose project mounts a persistent volume. [Deployment guide](docs/deployment.md)
- If parsing a PDF yields no text, try the OCR extra and system Tesseract on a scanned document. If the web app cannot connect, start the API on port 8000 and check `/api/health`. [Troubleshooting](docs/faq.md)
- Set credentials in the environment for live generation and select a compatible model. The playground is a trusted single-user application. [Provider setup](docs/integrations.md) · [Security policy](SECURITY.md)

## Contributing and license

See [contribution instructions](CONTRIBUTING.md), [community standards](CODE_OF_CONDUCT.md), [milestones](PROJECT_PLAN.md), and [verification and limitations](PROGRESS.md). Code is [MIT licensed](LICENSE). The [Atlas dataset](src/ragforge/data/LICENSE.md) is released under CC0.
