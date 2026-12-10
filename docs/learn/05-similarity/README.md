# 05 · Vector similarity

## Prerequisites and objectives

Complete lesson 04. Interpret cosine, dot product and Euclidean rankings.

## How it works

Dot product sums coordinate-wise products. Cosine divides the dot product by the product of vector norms. Euclidean distance is the square root of the sum of squared coordinate differences. The SDK negates distance so every ranking uses larger-is-better scores. For unit vectors, squared Euclidean distance equals 2 − 2 × cosine. Zero vectors receive cosine score zero.

```mermaid
flowchart LR
  Q[Query vector] --> D[Compare to rows] --> S[Sort scores] --> K[Top K]
```

## Run the example

From the repository root after `python -m pip install -e .`:

```bash
python docs/learn/05-similarity/example.py
```

Open [the companion notebook](lesson.ipynb) from an environment where the package is installed. In Colab, upload the repository checkout and run `%pip install -e /content/RAGForge` before running the example cell.

## Example and expected behavior

Cosine ties the first two indexed vectors. Dot ranks `[3, 0]` first and Euclidean ranks `[1, 0]` first.

## Where to use it

Compare normalized text embeddings with cosine. Choose dot only when vector magnitude carries meaning for your model.

## Exercise

Add a zero vector and predict its three scores.

Review [the solution](solutions.md) after trying the change.

## Troubleshooting

Check metric direction when integrating a service that returns distances. Changing ordering alone cannot repair mismatched encoder spaces.

## References

- [NumPy norm documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html)
