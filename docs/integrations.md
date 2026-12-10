# Integrations

## Install selectable extras

Run `python -m pip install -e ".[api,parsers,ml]"` from the checkout. The core uses NumPy, Pydantic, PyYAML and HTTPX. Add extras independently for browser serving (`api`), PDF/DOCX (`parsers`), neural models and reranking (`ml`), FAISS (`faiss`), Chroma (`chroma`), Qdrant (`qdrant`), OCR (`ocr`), and joint image-text search (`multimodal`).

```yaml
embedding:
  provider: sentence-transformers
  model: sentence-transformers/all-MiniLM-L6-v2
retrieval:
  method: hybrid
  top_k: 4
  candidates: 15
  reranker: cross-encoder
generation:
  provider: ollama
  model: qwen2.5:3b
  max_tokens: 350
  timeout: 45
  retries: 1
```

Start Ollama and pull your chosen model before querying. Change `OLLAMA_HOST` if the service uses a different host. The offline mock needs neither a model nor a key. [Ollama API](https://docs.ollama.com/api/introduction) · [Sentence Transformers usage](https://sbert.net/docs/sentence_transformer/usage/usage.html)

## Provider settings

| Generation provider | Credential | Endpoint behavior |
| --- | --- | --- |
| mock | None | Extractive offline baseline |
| ollama | Optional `OLLAMA_API_KEY` | Uses `OLLAMA_HOST` with the native chat API |
| openai | `OPENAI_API_KEY` | Chat Completions |
| gemini | `GEMINI_API_KEY` | Gemini OpenAI-compatible chat surface |
| anthropic | `ANTHROPIC_API_KEY` | Messages API |
| compatible | Optional `RAGFORGE_OPENAI_API_KEY` | Set `RAGFORGE_OPENAI_BASE_URL` including the API version path |

Use a verified HTTPS URL for any provider configured with an API key. A keyless local Ollama service can use HTTP.

Use a model compatible with the listed endpoint and generation fields. OpenAI, Ollama and compatible endpoints can also supply embeddings. Choose `embedding.provider` and `embedding.model` independently from generation. Changing the encoder requires a fresh vector index. Configure credentials in your shell or Compose environment. Some model endpoints restrict temperature, token parameters, and available features. [OpenAI Chat Completions](https://platform.openai.com/docs/api-reference/chat) · [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai) · [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create)

## Vector stores

`store.backend` accepts `numpy`, `faiss`, `chroma` and `qdrant`. FAISS uses flat CPU search and Qdrant uses in-process local mode. Chroma uses a local ephemeral collection outside Windows or a server collection via its HTTP client. Set `RAGFORGE_CHROMA_HOST` and `RAGFORGE_CHROMA_PORT` for server mode. If you set `RAGFORGE_CHROMA_TOKEN`, use a verified HTTPS endpoint. Set `RAGFORGE_CHROMA_TLS=1` with a hostname, or use an `https://` URL as the host. Windows uses the server mode because the upstream local native index can terminate the process. [FAISS](https://faiss.ai/) · [Chroma](https://docs.trychroma.com/) · [Chroma Windows issue](https://github.com/chroma-core/chroma/issues/6052) · [Qdrant](https://qdrant.tech/documentation/)

Configure `store.path` in the SDK to persist the portable snapshot. Metadata filters match document metadata before ranking. Use a dedicated Chroma database or service account with permission to create, query and remove collections. Local snapshot data is authoritative across restarts. Statistics for a remote service must account for network latency and its own index settings.

## OCR and multimodal

Install Tesseract on the host and expose it on PATH to enable OCR. Add `.[ocr,parsers]` and set `loader.ocr: true` for the SDK. In the playground the server operator also sets `RAGFORGE_ALLOW_OCR=1`. The `ImageTextIndex` example uses CLIP for local text-to-image search. See the [multimodal lesson](learn/14-multimodal/README.md). [Tesseract documentation](https://tesseract-ocr.github.io/tessdoc/)
