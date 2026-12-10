# 02 · Ingestion and preprocessing

## Prerequisites and objectives

Complete lesson 01 and understand strings. Parse source bytes and preserve source identity and metadata.

## How it works

A raw file may contain formatting, control characters, or collections of records. Parsing extracts meaningful units. Preprocessing normalizes whitespace and line endings before indexing. A location hash identifies the source-page pair and a separate content hash detects duplicates. Chunk offsets refer to the normalized text, so retain the original source for display.

```mermaid
flowchart LR
  F[File bytes] --> L[Bounded parser] --> D[Document and metadata] --> P[Preprocessor]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/02-ingestion/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

A CSV row such as `field recorder,3` becomes `field recorder | 3`.

## Where to use it

Preserve page-level provenance when ingesting PDFs and topic metadata when importing a catalog.

## Exercise

Load a second file with the same content and inspect the fingerprints and document IDs.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Text ingestion expects UTF-8. PDF parsing and DOCX require the parsers extra. Enable OCR only when the Tesseract executable and the OCR extra are installed.

## References

- [Python CSV reference](https://docs.python.org/3/library/csv.html)
- [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)
