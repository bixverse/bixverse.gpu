# GPU-accelerated UMAP

## Intro

`bixverse.gpu` provides a GPU-accelerated
[UMAP](https://arxiv.org/abs/1802.03426) via
[`umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/umap_gpu.md).
The surface mirrors the CPU version in
[manifoldsR](https://bixverse.github.io/manifoldsR/articles/umap.html),
so if you’ve used that, you already know how to drive this. Kernels run
on [cubecl with the wgpu backend](https://github.com/tracel-ai/cubecl),
so any compatible GPU works (including Apple Silicon).

Current split of work:

- **kNN graph construction**: GPU. Four backends (`"nndescent"`,
  `"ivf"`, `"exhaustive"`, `"pipnn"`). PiPNN builds its graph on the CPU
  and searches it on the GPU.
- **Fuzzy simplicial set + init** (spectral, PCA, or random): CPU.
  Porting these to GPU is on the roadmap.
- **Embedding optimisation**: GPU. Adam on device
  (`optimiser = "adam_gpu"`) is the default and usually the fastest.

The two heavy hitters (kNN, optimisation) run on the GPU, which is where
most of the wall-clock sits for medium-to-large data. The CPU-side init
and fuzzy-membership steps are comparatively cheap.

If you haven’t read the manifoldsR UMAP vignette, that one covers what
UMAP is good at (cluster separation) and where it falls over (continuous
manifolds). Both caveats apply here; only the compute path is different.

``` r

library(bixverse.gpu)
library(manifoldsR)
library(data.table)
#> 
#> Attaching package: 'data.table'
#> The following object is masked from 'package:base':
#> 
#>     %notin%
library(ggplot2)
```

> **Note**
>
> Vignettes were built locally on a MacBook Pro M1 Max. The GH runners
> were just too slow and do not have proper GPU support. This gives an
> idea of speed on a decent, but older machine.

## Generating data

Focus is on the case UMAP handles well: clustered data. 50k points
across 25 clusters in 32D. Small enough to run fast, big enough that the
GPU optimiser has something to chew on.

``` r

set.seed(42L)

cluster_data <- manifold_synthetic_data(
  type = "clusters",
  n_samples = 50000L,
  dim = 32L,
  parameters = params_clusters(n_clusters = 25L)
)
```

## Running UMAP on GPU

Default call: NN-descent on GPU for kNN, spectral init on CPU, GPU Adam
for the embedding.

``` r

umap_default <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  min_dist = 0.5,
  spread = 1.0,
  knn_method = "nndescent",
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df <- as.data.table(umap_default) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, default (NN-descent + adam_gpu)")
```

![](gpu_umap_files/figure-html/umap%20default-1.png)

Clusters separate cleanly.

## Choosing a kNN backend

Four GPU backends via `knn_method`:

- **`"nndescent"`**: the NN-descent kNN graph itself, no index and no
  search. Solid default.
- **`"ivf"`**: inverted file index over Voronoi cells. Wins on large
  data where an approximate answer is fine.
- **`"exhaustive"`**: exact brute force. Small data or ground-truth
  checks. Quadratic in N, gets painful fast.
- **`"pipnn"`**: a PiPNN graph, built on the CPU and beam searched on
  the GPU. `pipnn_r` sets its maximum out-degree and the `beam_*` knobs
  apply too.

Tuning knobs live in
[`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md),
defaults are fine for most cases.

### IVF backend

``` r

umap_ivf <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  knn_method = "ivf",
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_ivf <- as.data.table(umap_ivf) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_ivf[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_ivf, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, IVF kNN")
```

![](gpu_umap_files/figure-html/umap%20ivf-1.png)

### Exhaustive backend

``` r

umap_exhaustive <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  knn_method = "exhaustive",
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_ex <- as.data.table(umap_exhaustive) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_ex[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_ex, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, exhaustive kNN")
```

![](gpu_umap_files/figure-html/umap%20exhaustive-1.png)

### PiPNN backend

``` r

umap_pipnn <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  knn_method = "pipnn",
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_pipnn <- as.data.table(umap_pipnn) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_pipnn[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_pipnn, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, PiPNN kNN")
```

![](gpu_umap_files/figure-html/umap%20pipnn-1.png)

Structurally the embeddings agree. Differences you see are within the
noise of UMAP’s non-deterministic optimisation. The approximate methods
are indistinguishable from exact for downstream analysis.

## Choosing an optimiser

Ten optimisers via `params_umap_gpu(optimiser = ...)`:

- **`"adam_gpu"`**: GPU Adam, full optimisation on device with parallel
  gradient collection. Default, usually fastest.
- **`"ibumap_gpu"`**: replaces negative sampling with a repulsive field
  on an FFT grid. 2D only. `"ibumap"` is the CPU version,
  `"ibumap_moments"` (CPU) uses the form of the field from the ibUMAP
  paper.
- **`"adam_v06_gpu"`** / **`"adam_v06"`**: the Adam of umap-learn 0.6,
  meant to pair with `init = "recursive"`.
- **`"adam_parallel"`**: CPU parallel Adam (the fast `manifoldsR`
  default). Handy if you want to keep the optimiser on CPU while still
  using the GPU kNN backend.
- **`"adam"`**: sequential CPU Adam. Can produce slightly cleaner
  embeddings on small data.
- **`"sgd"`**: classic stochastic gradient descent, as in the original
  UMAP paper. Slower, worth trying on continuous manifolds where you
  want a low `min_dist` to shine.
- **`"sgd_parallel"`**: the same SGD, lock-free (Hogwild!) over all
  threads. Not reproducible run to run with more than one thread.

With `n_epochs = NULL` every optimiser gets 500 epochs up to 10,000
samples and 200 above.

With `backend = "mlx"` the kNN search and all `_gpu` optimisers run on
MLX.

### ibUMAP optimiser

``` r

umap_ib <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  min_dist = 0.5,
  umap_params = params_umap_gpu(optimiser = "ibumap_gpu"),
  seed = 42L,
  .verbose = FALSE
)

plot_df_ib <- as.data.table(umap_ib) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_ib[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_ib, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, ibumap_gpu optimiser")
```

![](gpu_umap_files/figure-html/umap%20ibumap-1.png)

### SGD optimiser

``` r

umap_sgd <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  min_dist = 0.3, # SGD prefers smaller min_dist
  knn_method = "nndescent",
  umap_params = params_umap_gpu(optimiser = "sgd"),
  seed = 42L,
  .verbose = FALSE
)

plot_df_sgd <- as.data.table(umap_sgd) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_sgd[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_sgd, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, SGD optimiser")
```

![](gpu_umap_files/figure-html/umap%20sgd-1.png)

### Parallel Adam optimiser

CPU parallel Adam (the
[`manifoldsR::umap()`](https://bixverse.github.io/manifoldsR/reference/umap.html)
default). Useful as a reference or when you want the optimiser on CPU
and the kNN on GPU.

``` r

umap_ap <- umap_gpu(
  data = cluster_data$data,
  k = 15L,
  min_dist = 0.5,
  knn_method = "nndescent",
  umap_params = params_umap_gpu(optimiser = "adam_parallel"),
  seed = 42L,
  .verbose = FALSE
)

plot_df_ap <- as.data.table(umap_ap) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_ap[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_ap, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, adam_parallel optimiser")
```

![](gpu_umap_files/figure-html/umap%20adam%20parallel-1.png)

## Using a pre-computed kNN graph

Already have a `NearestNeighbours` object (from `manifoldsR` or from one
of the kNN routines in this package)? Hand it to
[`umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/umap_gpu.md)
via the `knn` argument and skip the graph build. Handy when sweeping
UMAP parameters.

``` r

knn_precomputed <- generate_knn_graph_gpu(
  data = cluster_data$data,
  k = 15L,
  .verbose = FALSE
)

umap_from_knn <- umap_gpu(
  data = cluster_data$data,
  knn = knn_precomputed,
  k = 15L,
  min_dist = 0.5,
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_knn <- as.data.table(umap_from_knn) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_knn[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_knn, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, pre-computed kNN")
```

![](gpu_umap_files/figure-html/umap%20precomputed%20knn-1.png)

Sweeping `min_dist` is essentially free now; the expensive kNN build
only runs once:

``` r

umap_wide <- umap_gpu(
  data = cluster_data$data,
  knn = knn_precomputed,
  k = 15L,
  min_dist = 1.0,
  umap_params = params_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_wide <- as.data.table(umap_wide) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_wide[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_wide, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("umap_gpu, min_dist = 1.0")
```

![](gpu_umap_files/figure-html/umap%20min%20dist%20sweep-1.png)

## densMAP

UMAP throws local density away. densMAP ([Narayan et al.,
2021](https://www.nature.com/articles/s41587-020-00801-7)) adds a term
that keeps it: tight populations stay tight, diffuse ones stay diffuse.
[`densmap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/densmap_gpu.md)
takes the same arguments as
[`umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/umap_gpu.md)
plus `dens_params` from
[`manifoldsR::params_densmap()`](https://bixverse.github.io/manifoldsR/reference/params_densmap.html)
(`lambda = 2.0`, `frac = 0.3`, `var_shift = 0.1`). `lambda = 0` gives
plain UMAP. The `adam_v06` and `ibumap` optimisers, GPU variants
included, are not available here.

``` r

densmap_res <- densmap_gpu(
  data = cluster_data$data,
  k = 15L,
  dens_params = params_densmap(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_dens <- as.data.table(densmap_res) |>
  setnames(c("densMAP1", "densMAP2"))
plot_df_dens[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_dens, aes(x = densMAP1, y = densMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("densmap_gpu")
```

![](gpu_umap_files/figure-html/densmap-1.png)

## Anchor UMAP

UMAP doesn’t care much where a cluster ends up relative to the others.
[`anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_umap_gpu.md)
adds the global term of
[AnchorMap](https://github.com/jacobgil/anchormap): the correlation
between the distances in the embedding and the ranks of the distances in
the data, from every point to 64 random landmarks. The term switches off
after 30% of the epochs, so that the clusters can separate again. 2D
only. It runs on the ibUMAP optimisers (`"ibumap_gpu"` is the default
here) or `"adam_parallel"`.

``` r

anchor_umap <- anchor_umap_gpu(
  data = cluster_data$data,
  k = 15L,
  anchor_params = params_anchor_umap_gpu(),
  seed = 42L,
  .verbose = FALSE
)

plot_df_anchor <- as.data.table(anchor_umap) |>
  setnames(c("UMAP1", "UMAP2"))
plot_df_anchor[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_anchor, aes(x = UMAP1, y = UMAP2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("anchor_umap_gpu")
```

![](gpu_umap_files/figure-html/anchor%20umap-1.png)

Rank correlation between the cluster centre distances in the data and in
the embedding, against plain UMAP with the same optimiser:

``` r

centre_cor <- function(embd) {
  centre_dist <- function(x) {
    dist(rowsum(x, cluster_data$membership) / c(table(cluster_data$membership)))
  }
  cor(
    centre_dist(cluster_data$data),
    centre_dist(embd),
    method = "spearman"
  )
}

data.table(
  method = c("umap_gpu (ibumap_gpu)", "anchor_umap_gpu"),
  spearman = round(c(centre_cor(umap_ib), centre_cor(anchor_umap)), 3)
)
#>                   method spearman
#>                   <char>    <num>
#> 1: umap_gpu (ibumap_gpu)    0.348
#> 2:       anchor_umap_gpu    0.614
```

The knobs are in
[`params_anchor_umap_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_umap_gpu.md).
`weight` is not on the scale of the t-SNE one. The distances are those
of the matrix you hand in: a batch effect in there ends up in the
arrangement of the clusters.

## When does the GPU version pay off?

The CPU version in `manifoldsR` is already fast: parallel Adam, faer
under the hood, full SIMD kNN toolkit. On Apple Silicon it’s especially
competitive because wgpu doesn’t expose proper tensor-core equivalents
on that hardware. On tall matrices with many samples the GPU optimiser
and GPU kNN clearly pull ahead. On smaller data, kernel launch and
host-device transfer overhead can wipe out the win.

Rough shape:

- Below ~10k points: `manifoldsR`’s CPU parallel Adam is competitive or
  faster. GPU pays a fixed setup cost.
- 10k to 100k: GPU pulls ahead, especially with `"ivf"` or
  `"nndescent"`.
- Above 100k: GPU clearly faster, scales more gracefully with N.

Other axis is the kNN backend. `"exhaustive"` is quadratic in N, keep it
for smaller data or ground-truth checks. `"ivf"` and `"nndescent"` are
the workhorses.

## Conclusions

Same mental model as CPU UMAP, same knobs, same caveats (UMAP is a
visualisation tool, not a metric space!). Current pipeline is a hybrid:
kNN and optimisation on GPU, fuzzy membership and init still on CPU.
Both CPU steps are cheap and the GPU parts already deliver most of the
speedup, but they’ll move to GPU eventually.

Downstream this ties into the single cell workflow: PCA on GPU, Harmony
v2 on GPU, kNN on GPU, then UMAP on GPU. Minimum number of CPU handoffs
in the reduce-embed-visualise chain.
