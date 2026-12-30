# Rust-based anchor UMAP (GPU)

UMAP plus a term that keeps the order of large distances, so that the
distances between clusters mean something. The term is the correlation
between the distances in the embedding and the ranks of the distances in
`data`, from every point to a few random landmarks. The kNN search and,
by default, the optimiser run on the GPU. 2D only.

## Usage

``` r
anchor_umap_gpu(
  data,
  knn = NULL,
  n_dim = 2L,
  k = 15L,
  min_dist = 0.5,
  spread = 1,
  knn_method = c("nndescent", "exhaustive", "ivf", "pipnn"),
  nn_params = params_nn_gpu(),
  umap_params = params_umap_gpu(optimiser = "ibumap_gpu"),
  anchor_params = params_anchor_umap_gpu(),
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

  Optional `NearestNeighbours` class. If provided, anchor UMAP will skip
  the k-nearest neighbour graph generation and use this one. Defaults to
  `NULL`. See
  [`manifoldsR::new_nearest_neighbour()`](https://bixverse.github.io/manifoldsR/reference/new_nearest_neighbour.html)
  for details.

- n_dim:

  Integer. Number of dimensions in the embedding space. Only `2L` is
  supported. Defaults to `2L`.

- k:

  Integer. Number of nearest neighbours to consider for manifold
  approximation. Defaults to `15L`.

- min_dist:

  Numeric. Minimum distance between points in the embedding. Must be
  \>= 0. Defaults to `0.5`.

- spread:

  Numeric. Effective scale of embedded points. Defaults to `1.0`.

- knn_method:

  Character. (Approximate) Nearest neighbour method to use. One of
  `"nndescent"`, `"exhaustive"`, `"ivf"` or `"pipnn"`, see
  [`umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/umap_gpu.md).

- nn_params:

  Named list. Nearest neighbour search parameters, see
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- umap_params:

  Named list. UMAP (GPU) algorithm parameters, see
  [`params_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_umap_gpu.md).
  The optimiser has to be one of `"ibumap_gpu"` (the default here),
  `"ibumap"`, `"ibumap_moments"` or `"adam_parallel"`.

- anchor_params:

  Named list. The parameters of the distance term, see
  [`params_anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_umap_gpu.md).

- seed:

  Integer. Random seed for reproducibility. Defaults to `42L`.

- backend:

  String. One of `c("wgpu", "mlx")`. `"mlx"` runs the kNN search and the
  `"ibumap_gpu"` optimiser on MLX (Apple Silicon, needs a build with the
  MLX backend, see
  [`mlx_available()`](https://bixverse.github.io/bixverse.gpu/reference/mlx_available.md)).
  CPU optimisers stay on the CPU.

- .verbose:

  Logical. Controls verbosity. Defaults to `TRUE`.

## Value

A numerical matrix with dimensions samples x 2 containing the anchor
UMAP embedding.

## Details

The distances are measured in the space you hand in: a batch effect in
`data` ends up in the arrangement of the clusters.

## References

Gildenblat and Pahnke, AnchorMap, 2026
