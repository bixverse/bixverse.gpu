# Run NMF (HALS) on the GPU over meta cells

**\[experimental\]** GPU counterpart of
[`bixverse::rs_nmf_single_mc()`](https://bixverse.github.io/bixverse/reference/rs_nmf_single_mc.html).
Assumes that the sparse data is pre-filtered for the cells/genes you
wish to include. Indices in the sparse data need to be 0-indexed.

## Usage

``` r
rs_nmf_single_mc_gpu(
  sparse_data,
  k,
  preprocessing,
  use_second_layer,
  nmf_hals_params,
  seed,
  backend = "wgpu",
  verbose
)
```

## Arguments

- sparse_data:

  A named list with the meta cell counts, see
  [`bixverse::mc_counts_to_list()`](https://bixverse.github.io/bixverse/reference/mc_counts_to_list.html).

- k:

  Integer. Number of latent factors to return. At most 128, the GPU
  solver's rank cap.

- preprocessing:

  String. One of `c("none", "sd", "sqrt_sd")`.

- use_second_layer:

  Boolean. If `TRUE`, runs NMF on normalised counts.

- nmf_hals_params:

  Named list. Contains the NMF parameters.

- seed:

  Integer. Random seed for initialisation.

- backend:

  String. `"wgpu"` or `"mlx"` (Apple Silicon, needs a build with the MLX
  backend, see
  [`mlx_available()`](https://bixverse.github.io/bixverse.gpu/reference/mlx_available.md)).

- verbose:

  Integer. `0L` - quiet; `1L` - normal verbosity; `2L` - detailed
  verbosity.

## Value

A list with `w`, `h`, `final_loss`, `n_iter`, `converged`.
