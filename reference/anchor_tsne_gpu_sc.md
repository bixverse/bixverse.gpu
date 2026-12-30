# Run anchor t-SNE on a SingleCells object (GPU)

Pulls an embedding (defaulting to PCA) off the object, runs
[`anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_tsne_gpu.md)
on it and writes the resulting embedding back into
`sc_cache$other_embeddings[[slot_name]]`. The large distances are those
of `embd_to_use`: pick a batch-corrected embedding if you have batches.

t-SNE derives the number of neighbours from `perplexity` on the Rust
side (the usual `3 * perplexity` convention). To avoid a silent mismatch
with the cached kNN, `use_knn` defaults to `FALSE`: every call generates
a fresh GPU kNN sized to the requested perplexity. Handy for sweeping
perplexities since the kNN is cheap on GPU.

## Usage

``` r
anchor_tsne_gpu_sc(
  object,
  use_knn = FALSE,
  embd_to_use = "pca",
  slot_name = "anchor_tsne",
  no_embd_to_use = NULL,
  modality = c("rna", "adt", "atac", "wnn"),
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

- object:

  `SingleCells` (or `SingleCellsMultiModal`), `SingleCellsSubset` or
  `MetaCells` class.

- use_knn:

  Boolean. Defaults to `FALSE`. Set to `TRUE` to reuse the cached kNN;
  only sensible when the stored `k` is at least `3 * perplexity`.

- embd_to_use:

  String. The embedding to use. Must be available in the object for the
  chosen modality.

- slot_name:

  String. The name of this embedding within the object. Defaults to
  `"anchor_tsne"`.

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

- perplexity:

  Numeric. Perplexity parameter. Typical values between 5 and 50.
  Defaults to `20.0`.

- approx_type:

  String. Approximation method. One of `"fft_spline_gpu"` (the default)
  or `"fft_3k_gpu"` on the GPU, `"fft_spline"`, `"fft"` or `"fft_3k"` on
  the CPU. See
  [`tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/tsne_gpu.md).

- knn_method:

  String. GPU (approximate) nearest neighbour method. One of
  `c("ivf", "exhaustive", "nndescent", "pipnn")`. Default is `"ivf"`
  here, as it deals usually better with the high k in tSNE.

- nn_params:

  Named list. GPU kNN parameters, see
  [`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md).

- tsne_params:

  Named list. t-SNE (GPU) parameters, see
  [`params_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_tsne_gpu.md).

- anchor_params:

  Named list. The parameters of the distance term, see
  [`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md).

- seed:

  Integer. For reproducibility.

- backend:

  String. One of `c("wgpu", "mlx")`. `"mlx"` moves the kNN search and
  the `_gpu` optimisers to MLX, see
  [`anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_tsne_gpu.md).

- .verbose:

  Boolean or integer. Controls verbosity.

## Value

The object with an `"anchor_tsne"` embedding added. If the requested
embedding is missing, errors.

## See also

[`anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_tsne_gpu.md),
[`tsne_gpu_sc()`](https://bixverse.github.io/bixverse.gpu/reference/tsne_gpu_sc.md),
[`anchor_umap_gpu_sc()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_umap_gpu_sc.md)
