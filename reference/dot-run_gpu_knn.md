# Run a GPU kNN search on an embedding

Run a GPU kNN search on an embedding

## Usage

``` r
.run_gpu_knn(embd, k, knn_method, nn_params, seed, backend, .verbose)
```

## Arguments

- embd:

  Numeric matrix. Cells x dimensions, with the cell names as row names.

- k:

  Integer. Number of neighbours.

- knn_method:

  String. One of
  `c("nndescent", "cagra", "exhaustive", "ivf", "pipnn")`.

- nn_params:

  List. Output of
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- seed:

  Integer. For reproducibility.

- backend:

  String. One of `c("wgpu", "mlx")`.

- .verbose:

  Boolean or integer. Controls verbosity.

## Value

A `SingleCellNearestNeighbour`.
