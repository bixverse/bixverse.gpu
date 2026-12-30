# Wrapper function to generate anchor UMAP parameters (GPU version)

Wrapper function to generate anchor UMAP parameters (GPU version)

## Usage

``` r
params_anchor_umap_gpu(
  weight = 0.2,
  end = 0.3,
  fade = 0.1,
  n_landmarks = 64L,
  refresh = 4L
)
```

## Arguments

- weight:

  Numeric. Weight of the distance term. `0` gives plain UMAP. Not on the
  same scale as the weight in
  [`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md).
  Defaults to `0.2`.

- end:

  Numeric. Fraction of the run after which the term is off. The clusters
  need the rest of the run to separate again. Defaults to `0.3`.

- fade:

  Numeric. Fraction of the run, up to `end`, over which the weight falls
  to zero. Defaults to `0.1`.

- n_landmarks:

  Integer. Number of random landmarks every point is compared to. Fewer
  are cheaper, but noisier. Defaults to `64L`.

- refresh:

  Integer. Number of epochs a set of landmarks is kept. Defaults to
  `4L`.

## Value

A named list with the following elements:

- weight - Numeric. Weight of the distance term. `0` gives plain UMAP.
  Not on the same scale as the weight in
  [`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md).
  Defaults to `0.2`.

- end - Numeric. Fraction of the run after which the term is off. The
  clusters need the rest of the run to separate again. Defaults to
  `0.3`.

- fade - Numeric. Fraction of the run, up to `end`, over which the
  weight falls to zero. Defaults to `0.1`.

- n_landmarks - Integer. Number of random landmarks every point is
  compared to. Fewer are cheaper, but noisier. Defaults to `64L`.

- refresh - Integer. Number of epochs a set of landmarks is kept.
  Defaults to `4L`.

## References

Gildenblat and Pahnke, AnchorMap, 2026
