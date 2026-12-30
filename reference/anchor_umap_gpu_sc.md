# Run anchor UMAP on a SingleCells object (GPU)

Pulls an embedding (defaulting to PCA) off the object, runs
[`anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_umap_gpu.md)
on it and writes the resulting embedding back into
`sc_cache$other_embeddings[[slot_name]]`. The large distances are those
of `embd_to_use`: pick a batch-corrected embedding if you have batches.

When `use_knn = TRUE` (the default), the kNN graph already stored on the
object is reused via
[`bixverse::sc_knn_to_nearest_neighbours()`](https://bixverse.github.io/bixverse/reference/sc_knn_to_nearest_neighbours.html).
Otherwise a fresh GPU kNN is built from the chosen embedding.

## Usage

``` r
anchor_umap_gpu_sc(
  object,
  use_knn = TRUE,
  embd_to_use = "pca",
  slot_name = "anchor_umap",
  no_embd_to_use = NULL,
  modality = c("rna", "adt", "atac", "wnn"),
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

- object:

  `SingleCells` (or `SingleCellsMultiModal`), `SingleCellsSubset` or
  `MetaCells` class.

- use_knn:

  Boolean. Use the kNN graph found in the object. Defaults to `TRUE`.
  Only reused if the modality lines up; otherwise a fresh GPU kNN is
  generated.

- embd_to_use:

  String. The embedding to use. Must be available in the object for the
  chosen modality.

- slot_name:

  String. The name of this embedding within the object. Defaults to
  `"anchor_umap"`.

- no_embd_to_use:

  Optional integer. Number of embedding dimensions to use. If `NULL`,
  all will be used.

- modality:

  String. On which modality to run it. One of
  `c("rna", "adt", "atac", "wnn")`. `"adt"` and `"wnn"` need a
  `SingleCellsMultiModal`, `"atac"` a `SingleCellsMultiModal` or a
  `SingleCellsAtac`.

- n_dim:

  Integer. Number of dimensions. Only `2L` is supported. Defaults to
  `2L`.

- k:

  Integer. Number of nearest neighbours. Defaults to `15L`.

- min_dist:

  Numeric. Minimum distance between embedded points. Defaults to `0.5`.

- spread:

  Numeric. Effective scale of embedded points. Defaults to `1.0`.

- knn_method:

  String. GPU (approximate) nearest neighbour method. One of
  `c("nndescent", "exhaustive", "ivf", "pipnn")`.

- nn_params:

  Named list. GPU kNN parameters, see
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- umap_params:

  Named list. UMAP (GPU) parameters, see
  [`params_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_umap_gpu.md).
  The optimiser has to be one of `"ibumap_gpu"` (the default here),
  `"ibumap"`, `"ibumap_moments"` or `"adam_parallel"`.

- anchor_params:

  Named list. The parameters of the distance term, see
  [`params_anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_umap_gpu.md).

- seed:

  Integer. For reproducibility.

- backend:

  String. One of `c("wgpu", "mlx")`. `"mlx"` runs the kNN search and the
  `"ibumap_gpu"` optimiser on MLX, see
  [`anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_umap_gpu.md).

- .verbose:

  Boolean or integer. Controls verbosity.

## Value

The object with an `"anchor_umap"` embedding added. If the requested
embedding is missing, errors.

## See also

[`anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_umap_gpu.md),
[`umap_gpu_sc()`](https://bixverse.github.io/bixverse.gpu/reference/umap_gpu_sc.md),
[`anchor_tsne_gpu_sc()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_tsne_gpu_sc.md)
