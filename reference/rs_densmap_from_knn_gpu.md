# densMAP implementation from a pre-computed kNN graph

**\[experimental\]** This is the wrapper function into the Rust
interface for densMAP and takes a pre-computed kNN graph, skipping the
graph build. GPU acceleration applies to the optimisation.

## Usage

``` r
rs_densmap_from_knn_gpu(
  embd,
  knn_data,
  n_dim,
  min_dist,
  spread,
  k,
  densmap_params,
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

  `NearestNeighbours` class from R.

- n_dim:

  Integer. Number of densMAP dimensions to return.

- min_dist:

  Numeric. Minimum distance to use.

- spread:

  Numeric. Spread parameter to use.

- k:

  Integer. Number of nearest neighbours to consider

- densmap_params:

  Named list. List that contains all of the key parameters for the UMAP
  generation, plus `lambda`, `frac` and `var_shift`, see
  [`manifoldsR::params_densmap()`](https://bixverse.github.io/manifoldsR/reference/params_densmap.html).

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

The densMAP embeddings.
