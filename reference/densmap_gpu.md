# Rust-based densMAP (GPU)

GPU counterpart of
[`manifoldsR::densmap()`](https://bixverse.github.io/manifoldsR/reference/densmap.html).
densMAP is UMAP plus a density-preserving term: tight populations stay
tight in the embedding and diffuse ones stay diffuse. The kNN search
and, by default, the Adam optimiser run on the GPU.

## Usage

``` r
densmap_gpu(
  data,
  knn = NULL,
  n_dim = 2L,
  k = 15L,
  min_dist = 0.5,
  spread = 1,
  knn_method = c("nndescent", "exhaustive", "ivf", "pipnn"),
  nn_params = params_nn_gpu(),
  umap_params = params_umap_gpu(),
  dens_params = manifoldsR::params_densmap(),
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

  Optional `NearestNeighbours` class. If provided, densMAP will skip the
  k-nearest neighbour graph generation and use this one. Defaults to
  `NULL`. See
  [`manifoldsR::new_nearest_neighbour()`](https://bixverse.github.io/manifoldsR/reference/new_nearest_neighbour.html)
  for details.

- n_dim:

  Integer. Number of dimensions in the embedding space. Defaults to
  `2L`.

- k:

  Integer. Number of nearest neighbours to consider for manifold
  approximation. Larger values result in more global structure being
  preserved. Defaults to `15L`.

- min_dist:

  Numeric. Minimum distance between points in the embedding. Controls
  how tightly points are packed. Smaller values result in more clustered
  embeddings. Must be \>= 0. Defaults to `0.5`. If you use SGD, consider
  reducing this!

- spread:

  Numeric. Effective scale of embedded points. Determines the scale at
  which embedded points will be spread out. Defaults to `1.0`.

- knn_method:

  Character. (Approximate) Nearest neighbour method to use. One of
  `"nndescent"`, `"exhaustive"`, `"ivf"` or `"pipnn"`. These are
  GPU-accelerated methods; `"pipnn"` builds its graph on the CPU and
  searches it on the GPU.

- nn_params:

  Named list. Nearest neighbour search parameters, see
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- umap_params:

  Named list. UMAP (GPU) algorithm parameters, see
  [`params_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_umap_gpu.md).
  The `"adam_v06"` and `"ibumap"` optimisers are not available for
  densMAP.

- dens_params:

  Named list. The density parameters, see
  [`manifoldsR::params_densmap()`](https://bixverse.github.io/manifoldsR/reference/params_densmap.html).
  `lambda = 0` gives plain UMAP.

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

A numerical matrix with dimensions samples x n_dim containing the
densMAP embedding.

## References

Narayan, et al., Nat Biotechnol, 2021
