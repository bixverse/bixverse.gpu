# Anchor tSNE implementation

**\[experimental\]** This is the wrapper function into the Rust
interface for GPU-accelerated anchor tSNE: tSNE plus a term that keeps
the order of large distances. GPU acceleration applies to the kNN search
and, with the `_gpu` approximations, the optimisation.

## Usage

``` r
rs_anchor_tsne_gpu(
  embd,
  knn_data,
  perplexity,
  approx_type,
  tsne_params,
  anchor_params,
  seed,
  backend = "wgpu",
  verbose
)
```

## Arguments

- embd:

  Numerical matrix. The data to use to generate the embeddings. Should
  be of dimensions samples x features.

- knn_data:

  `NearestNeighbours` class from R, or `NULL` to build the kNN graph.

- perplexity:

  Numeric. The tSNE perplexity parameter.

- approx_type:

  String. One of
  `c("fft_spline_gpu", "fft_3k_gpu", "fft_spline", "fft", "fft_3k")`.
  Which repulsive-force approximation to use.

- tsne_params:

  Named list. List that contains all of the key parameters for the tSNE
  generation.

- anchor_params:

  Named list. The parameters of the distance term, see
  [`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md).

- seed:

  Integer. Seed for reproducibility.

- backend:

  String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and the
  `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
  backend, see
  [`mlx_available()`](https://bixverse.github.io/bixverse.gpu/reference/mlx_available.md));
  CPU optimisers stay on the CPU.

- verbose:

  Integer. If `0L` -\> silent or `1L` for normal verbosity; `2L` for
  detailed verbosity.

## Value

The two-dimensional anchor tSNE embeddings.
