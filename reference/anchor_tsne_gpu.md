# Rust-based anchor t-SNE (GPU)

t-SNE plus a term that keeps the order of large distances, so that the
distances between clusters mean something. The term is the correlation
between the distances in the embedding and the ranks of the distances in
`data`, from every point to a few random landmarks. The kNN search and,
by default, the optimiser run on the GPU. 2D only.

## Usage

``` r
anchor_tsne_gpu(
  data,
  knn = NULL,
  n_dim = 2L,
  perplexity = 20,
  approx_type = c("fft_spline_gpu", "fft_3k_gpu", "fft_spline", "fft", "fft_3k"),
  knn_method = c("ivf", "exhaustive", "nndescent", "pipnn"),
  nn_params = params_nn_gpu(),
  tsne_params = params_tsne_gpu(),
  anchor_params = params_anchor_tsne_gpu(),
  seed = 42L,
  backend = c("wgpu", "mlx"),
  .verbose = TRUE
)
```

## Arguments

- data:

  Numerical matrix or data frame. The data to embed of shape samples x
  features. Will be coerced to a matrix.

- knn:

  Optional `NearestNeighbours` class. If provided, anchor t-SNE will
  skip the k-nearest neighbour graph generation and use this one.
  Defaults to `NULL`. See
  [`manifoldsR::new_nearest_neighbour()`](https://bixverse.github.io/manifoldsR/reference/new_nearest_neighbour.html)
  for details.

- n_dim:

  Integer. Number of dimensions in the embedding space. Only `2L` is
  supported. Defaults to `2L`.

- perplexity:

  Numeric. Perplexity parameter. Typical values are between 5 and 50.
  Defaults to `20.0`.

- approx_type:

  Character. Approximation method for computing repulsive forces. One of
  `"fft_spline_gpu"` (the default) or `"fft_3k_gpu"` on the GPU,
  `"fft_spline"`, `"fft"` or `"fft_3k"` on the CPU. See
  [`tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/tsne_gpu.md).
  There is no Barnes-Hut version.

- knn_method:

  Character. GPU-accelerated (approximate) nearest neighbour method to
  use. One of `"ivf"`, `"exhaustive"`, `"nndescent"` or `"pipnn"`.

- nn_params:

  Named list. Nearest neighbour search parameters, see
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- tsne_params:

  Named list. t-SNE (GPU) algorithm parameters, see
  [`params_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_tsne_gpu.md).

- anchor_params:

  Named list. The parameters of the distance term, see
  [`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md).

- seed:

  Integer. Random seed for reproducibility. Defaults to `42L`.

- backend:

  String. One of `c("wgpu", "mlx")`. `"mlx"` runs the kNN search and the
  `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
  backend, see
  [`mlx_available()`](https://bixverse.github.io/bixverse.gpu/reference/mlx_available.md)).
  CPU optimisers stay on the CPU.

- .verbose:

  Logical. Controls verbosity. Defaults to `TRUE`.

## Value

A numerical matrix with dimensions samples x 2 containing the anchor
t-SNE embedding.

## Details

The distances are measured in the space you hand in: a batch effect in
`data` ends up in the arrangement of the clusters. The number of
neighbours is derived from `perplexity` as in
[`tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/tsne_gpu.md).

## References

Gildenblat and Pahnke, AnchorMap, 2026
