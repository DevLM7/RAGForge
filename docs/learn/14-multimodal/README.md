# 14 · Multimodal RAG

## Prerequisites and objectives

Complete lessons 04 and 06. Understand joint image-text retrieval and document provenance.

## How it works

CLIP learns paired visual and textual embeddings in a shared coordinate space using contrastive training. Use cosine to rank image vectors against a text vector. PDF layout may require page images alongside OCR or text extraction. Preserve source and page provenance to render the exact evidence that a user can inspect.

```mermaid
flowchart LR
  I[Image or PDF page] --> E[Image encoder]; Q[Text query] --> T[Text encoder]; E --> S[Shared-space search]; T --> S
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/14-multimodal/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

The text query ranks the teaching vector for weather-chart.png first. The vectors are fixed for this exercise.

## Where to use it

Find a diagram by its subject, or retrieve the source PDF page that contains the relevant table.

## Exercise

Run a real image search over two local images.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Use the matching image and text encoder. Their dimensions alone cannot establish a shared embedding space.

## References

- [CLIP paper](https://arxiv.org/abs/2103.00020)
- [ColPali paper](https://arxiv.org/abs/2407.01449)
