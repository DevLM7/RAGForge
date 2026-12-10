# Frequently asked questions

## Why did the mock quote the wrong sentence?

It picks an evidence sentence by token overlap. Inspect the retrieved chunks first. If retrieval is correct, test a live generation provider with the same evidence and inspect its citations.

## Why is a local model downloading files?

Sentence Transformers and CLIP load pretrained weights at first use. Cache the weights before running offline. The core hash provider uses no weights and tests can run without network access.

## Why does PDF ingestion return no extractable text?

Scanned pages may contain only images. Install the OCR extra and the Tesseract executable, then activate OCR in the loader settings. Protected PDFs and files beyond the configured limits are rejected.

## Why did the index reject a new configuration?

The snapshot records its embedding provider, chunking and preprocessing signature. Use a fresh path and re-ingest when changing those settings. The playground rebuilds its index when applying settings.

## How do metadata filters work?

Pass an object of exact key/value matches to the SDK. The playground exposes an exact topic filter and accepts a topic during upload. Apply document access control in application code.

## Where are provider credentials stored?

Set them in the environment described in `.env.example`. Pipeline exports contain model names and configuration values. Keep server credentials and any local workspace state out of version control.
