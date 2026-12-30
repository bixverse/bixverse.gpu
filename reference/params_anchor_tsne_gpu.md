# Wrapper function to generate anchor t-SNE parameters (GPU version)

Wrapper function to generate anchor t-SNE parameters (GPU version)

## Usage

``` r
params_anchor_tsne_gpu(
  weight = 0.01,
  end = 1,
  fade = 0.2,
  n_landmarks = 64L,
  refresh = 4L
)
```

## Arguments

- weight:

  Numeric. Weight of the distance term. Higher values buy global
  structure with local structure. `0` gives plain t-SNE. Defaults to
  `0.01`.

- end:

  Numeric. Fraction of the run after which the term is off. Defaults to
  `1.0`.

- fade:

  Numeric. Fraction of the run, up to `end`, over which the weight falls
  to zero. Defaults to `0.2`.

- n_landmarks:

  Integer. Number of random landmarks every point is compared to. Fewer
  are cheaper, but noisier. Defaults to `64L`.

- refresh:

  Integer. Number of epochs a set of landmarks is kept. Defaults to
  `4L`.

## Value

A named list with the following elements:

- weight - Numeric. Weight of the distance term. Higher values buy
  global structure with local structure. `0` gives plain t-SNE. Defaults
  to `0.01`.

- end - Numeric. Fraction of the run after which the term is off.
  Defaults to `1.0`.

- fade - Numeric. Fraction of the run, up to `end`, over which the
  weight falls to zero. Defaults to `0.2`.

- n_landmarks - Integer. Number of random landmarks every point is
  compared to. Fewer are cheaper, but noisier. Defaults to `64L`.

- refresh - Integer. Number of epochs a set of landmarks is kept.
  Defaults to `4L`.

## References

Gildenblat and Pahnke, AnchorMap, 2026
