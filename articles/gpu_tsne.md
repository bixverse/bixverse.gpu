# GPU-accelerated t-SNE

## Intro

`bixverse.gpu` provides a t-SNE wrapper via
[`tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/tsne_gpu.md).
The kNN step runs on the GPU, and with the default
`approx_type = "fft_3k_gpu"` so does the optimiser: the embedding stays
on the device from the first epoch to the last.

If you want the algorithm background (perplexity, exaggeration
schedules, BH vs FFT, when to reach for t-SNE over UMAP), read the
[manifoldsR t-SNE
vignette](https://bixverse.github.io/manifoldsR/articles/tsne.html).
This vignette only covers what’s different here.

Current split of work:

- **kNN graph construction**: GPU. Four backends (`"nndescent"`,
  `"ivf"`, `"exhaustive"`, `"pipnn"`). PiPNN builds its graph on the CPU
  and searches it on the GPU.
- **Affinities**: CPU.
- **Gradient descent**: GPU with `"fft_3k_gpu"` (the default) or
  `"fft_spline_gpu"`. CPU with `"bh"`, `"bh_qd"`, `"fft"`, `"fft_3k"` or
  `"fft_spline"`.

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

Same clustered synthetic data as in the UMAP vignette.

``` r

set.seed(42L)

cluster_data <- manifold_synthetic_data(
  type = "clusters",
  n_samples = 50000L,
  dim = 32L,
  parameters = params_clusters(n_clusters = 25L)
)
```

## Running t-SNE on GPU

NN-descent on GPU for kNN, PCA init, and the default three-kernel FFT
optimiser on the GPU.

``` r

tsne_default <- tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  knn_method = "nndescent",
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df <- as.data.table(tsne_default) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, NN-descent + fft_3k_gpu")
```

![](gpu_tsne_files/figure-html/tsne%20default-1.png)

Clusters separate cleanly, as expected from t-SNE.

## Choosing a kNN backend

Four GPU backends via `knn_method`:

- **`"exhaustive"`**: exact brute force. Small data or ground-truth
  checks. Quadratic in N.
- **`"ivf"`**: inverted file index over Voronoi cells. Wins on large
  data where an approximate answer is fine. Works very well on strongly
  clustered data.
- **`"nndescent"`**: the NN-descent kNN graph itself, no index and no
  search. Loses ground at the high `k` t-SNE asks for.
- **`"pipnn"`**: a PiPNN graph, built on the CPU and beam searched on
  the GPU. `pipnn_r` sets its maximum out-degree.

Tuning knobs live in
[`params_nn_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_nn_gpu.md),
defaults are fine for most cases. The knobs are identical to the ones
described in the UMAP vignette.

### IVF backend

``` r

tsne_ivf <- tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  knn_method = "ivf",
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df_ivf <- as.data.table(tsne_ivf) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_ivf[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_ivf, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, IVF kNN")
```

![](gpu_tsne_files/figure-html/tsne%20ivf-1.png)

Structurally the embeddings agree. Differences are within the noise of
t-SNE’s non-deterministic optimisation.

### Exhaustive backend

``` r

tsne_exhaustive <- tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  knn_method = "exhaustive",
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df_exhaustive <- as.data.table(tsne_exhaustive) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_exhaustive[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_exhaustive, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, exhaustive kNN")
```

![](gpu_tsne_files/figure-html/tsne%20exhaustive-1.png)

Structurally the embeddings agree. Differences are within the noise of
t-SNE’s non-deterministic optimisation.

## Choosing an optimiser

Seven options via `approx_type`:

- **`"fft_3k_gpu"`**: the default. FFT-interpolated repulsion with three
  kernels (`q`, `q^2 dx`, `q^2 dy`), fully on the GPU. Always runs in
  fp32 (f64 kernels don’t run on Metal).
- **`"fft_spline_gpu"`**: also fully on the GPU. Spreads the points over
  a mesh of cubic B-splines and convolves once, with the gradient read
  off the potential. Closer to the exact forces than the interpolating
  variants.
- **`"bh"`**: Barnes-Hut on the CPU. `O(N log N)`.
- **`"bh_qd"`**: the quick-and-dirty Barnes-Hut from
  [qdtsne](https://github.com/libscran/qdtsne), on the CPU. Tree depth
  capped at `max_depth` in
  [`params_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_tsne_gpu.md)
  (default `7L`), repulsion computed once per leaf from its centre of
  mass. Coarser repulsive forces, faster than `"bh"`. Works on every
  platform. qdtsne recommends `max_depth` between 7 and
  10. 
- **`"fft"`**: FFT interpolation on the CPU with the classic four-term
  expansion. `O(N)` with a larger constant.
- **`"fft_3k"`**: the CPU twin of `"fft_3k_gpu"`. One forward and three
  inverse FFTs per epoch instead of four each.
- **`"fft_spline"`**: the CPU twin of `"fft_spline_gpu"`.

The CPU FFT variants run on the pure-Rust rustfft, so they work on every
platform.

The spline mesh on the GPU:

``` r

tsne_spline <- tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  approx_type = "fft_spline_gpu",
  knn_method = "ivf",
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df_spline <- as.data.table(tsne_spline) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_spline[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_spline, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, fft_spline_gpu")
```

![](gpu_tsne_files/figure-html/tsne%20fft%20spline-1.png)

And a CPU optimiser on the GPU kNN:

``` r

tsne_fft_3k <- tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  approx_type = "fft_3k",
  knn_method = "ivf",
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df_fft_3k <- as.data.table(tsne_fft_3k) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_fft_3k[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_fft_3k, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, fft_3k (CPU optimiser)")
```

![](gpu_tsne_files/figure-html/tsne%20fft%203k%20cpu-1.png)

`"fft_3k_gpu"` sums inside a grid box in whatever order the atomics
land, so two runs with the same seed agree in structure but not bit for
bit. If you need bitwise reproducibility, use one of the CPU optimisers.

If you see an FFT embedding relax into a gapless disc rather than
distinct cluster islands on very large data, that’s the equilibrium at
exaggeration = 1. Set `late_exag_factor` in
[`params_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_tsne_gpu.md)
to a value between 2 and 4 to pull the clusters apart. Same caveat as
the manifoldsR vignette.

### Timings

Same data, same kNN backend, only the optimiser changes.

``` r

approx_types <- c(
  "fft_3k_gpu",
  "fft_spline_gpu",
  "bh",
  "bh_qd",
  "fft",
  "fft_3k",
  "fft_spline"
)

timings <- rbindlist(lapply(approx_types, \(approx) {
  secs <- system.time(
    tsne_gpu(
      data = cluster_data$data,
      perplexity = 15,
      approx_type = approx,
      knn_method = "ivf",
      seed = 42L,
      .verbose = FALSE
    )
  )[["elapsed"]]
  data.table(approx_type = approx, seconds = round(secs, 2))
}))

timings
#>       approx_type seconds
#>            <char>   <num>
#> 1:     fft_3k_gpu    1.21
#> 2: fft_spline_gpu    1.14
#> 3:             bh    6.37
#> 4:          bh_qd    3.26
#> 5:            fft    5.55
#> 6:         fft_3k    3.52
#> 7:     fft_spline    2.74
```

## Using a pre-computed kNN graph

Sweeping t-SNE hyperparameters (perplexity, learning rate, exaggeration)
is usually where you spend the most time. Cache the kNN once and hand it
in.

``` r

knn_precomputed <- generate_knn_graph_gpu(
  data = cluster_data$data,
  k = 90L, # ~ 3 * perplexity for perplexity = 30
  knn_method = "ivf",
  .verbose = TRUE
)

tsne_from_knn <- tsne_gpu(
  data = cluster_data$data,
  knn = knn_precomputed,
  perplexity = 30,
  tsne_params = params_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)
#> Using provided kNN graph.

plot_df_knn <- as.data.table(tsne_from_knn) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_knn[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_knn, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("tsne_gpu, pre-computed kNN")
```

![](gpu_tsne_files/figure-html/tsne%20precomputed%20knn-1.png)

Note the kNN needs enough neighbours for the perplexity you’re using;
`k ≈ 3 * perplexity` is the usual rule.

## Anchor t-SNE

Where t-SNE puts a cluster relative to the others means very little.
[`anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/anchor_tsne_gpu.md)
adds the global term of
[AnchorMap](https://github.com/jacobgil/anchormap): the correlation
between the distances in the embedding and the ranks of the distances in
the data, from every point to 64 random landmarks. The term runs on the
GPU together with the optimiser. 2D only, and the Barnes-Hut optimisers
are not available.

``` r

anchor_tsne <- anchor_tsne_gpu(
  data = cluster_data$data,
  perplexity = 15,
  anchor_params = params_anchor_tsne_gpu(),
  seed = 42L,
  .verbose = TRUE
)

plot_df_anchor <- as.data.table(anchor_tsne) |>
  setnames(c("tSNE1", "tSNE2"))
plot_df_anchor[, cluster := as.factor(cluster_data$membership)]

ggplot(plot_df_anchor, aes(x = tSNE1, y = tSNE2)) +
  geom_point(aes(colour = cluster), size = 0.5, alpha = 0.5) +
  theme_bw() +
  theme(legend.position = "none") +
  ggtitle("anchor_tsne_gpu")
```

![](gpu_tsne_files/figure-html/anchor%20tsne-1.png)

Does it do what it says? Rank correlation between the cluster centre
distances in the data and in the embedding:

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
  method = c("tsne_gpu", "anchor_tsne_gpu"),
  spearman = round(c(centre_cor(tsne_spline), centre_cor(anchor_tsne)), 3)
)
#>             method spearman
#>             <char>    <num>
#> 1:        tsne_gpu    0.434
#> 2: anchor_tsne_gpu    0.489
```

`weight` in
[`params_anchor_tsne_gpu()`](https://bixverse.github.io/bixverse.gpu/reference/params_anchor_tsne_gpu.md)
buys global structure with local structure. The distances are those of
the matrix you hand in: a batch effect in there ends up in the
arrangement of the clusters.

## When does the GPU version pay off?

The CPU t-SNE in `manifoldsR` is already fast (Rust, SIMD kNN, FFT
optimiser). With a CPU optimiser the GPU only buys you the kNN, so the
payoff is the kNN share of the wall-clock. The `_gpu` optimisers move
the gradient descent over as well; check the timings above against your
own data size and hardware before assuming it wins.

`"nndescent"` and `"ivf"` are the kNN workhorses, `"exhaustive"` is for
ground-truth checks or small data. Due to usually higher k needed for
tSNE, the `"ivf"` index is the recommendation.

## Conclusions

Same mental model as CPU t-SNE, same knobs, same caveats (t-SNE is a
visualisation tool, cluster sizes and inter-cluster distances are not
meaningful, see the [manifoldsR
vignette](https://bixverse.github.io/manifoldsR/articles/tsne.html) for
the details). Anchor t-SNE pulls the cluster distances closer to the
data, but look at the correlation above before reading much into them.
With `"fft_3k_gpu"` and `"fft_spline_gpu"` the optimisation runs on the
device; the affinities are still computed on the CPU.
