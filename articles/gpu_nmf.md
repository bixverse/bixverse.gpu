# GPU-accelerated NMF

## Intro

NMF factorises the counts into `V ≈ W H` with everything non-negative,
which is why the components read as additive gene programmes rather than
the plus-and-minus directions PCA gives you. `bixverse` solves it with
HALS (hierarchical alternating least squares), and this package moves
that solver onto the GPU.

What actually runs on the GPU: both Gram products, both data products,
the two HALS sweeps, the column normalisation and the objective. `V`,
`W` and `H` stay resident, so the only thing crossing back per iteration
is a small partials vector.

What does not: the NNDSVD initialisation, and the whole consensus
machinery. Pooling the components across restarts, the local-density
filter, the k-means, the silhouette and the per-coordinate median all
run on the CPU, shared verbatim with `bixverse`. That is deliberate.
Those operate on a `(k * n_runs) x dim` matrix with `k * n_runs` in the
hundreds, so they are nowhere near the solve in cost and porting them
would buy nothing.

So where does the GPU actually help? Not on a data set this small. The
CPU solver shares its passes over the sparse matrix between random
restarts, and on the 7k cells below it beats the GPU, k sweep included.
The GPU uploads `V` once and every restart and every rank reuses it, but
the solves still run one after the other. Time both on your own data
before you commit to one.

One limit to know up front: the kernels tier their workgroup width by
rank and stop at 128. Ask for more and you get an error pointing you at
the CPU version, not a silent fallback.

The params, the result classes and everything downstream are identical
to the CPU versions. If you have not seen those, read the [bixverse
bag-of-genes
vignette](https://bixverse.github.io/bixverse/articles/bag_of_genes_single_cells.html)
first.

``` r

library(bixverse)
library(bixverse.gpu)
library(data.table)
library(ggplot2)
library(magrittr)
```

> **Note**
>
> Vignettes were built locally on a MacBook Pro M1 Max. The GH runners
> were just too slow and do not have proper GPU support. This gives an
> idea of speed on a decent, but older machine.

## Rebuilding a processed CD34

Same CD34 cells as the other single cell vignettes for meta cells. Load,
pick HVGs, PCA. No QC needed, the data is already filtered.

Rebuild the CD34 cell object (click to expand)

``` r

cd34_path <- download_cd34_data()

tempdir_cd34 <- tempdir()

sc_object <- SingleCells(dir_data = tempdir_cd34)

sc_object <- load_h5ad(object = sc_object, h5_path = cd34_path)
#>  Converting the cell-based data into the gene-based format.
#> Loading observations data from h5ad into the DuckDB.
#> Loading variables data from h5ad into the DuckDB.

sc_object <- find_hvg_sc(
  object = sc_object,
  hvg_no = 2000L,
  .verbose = FALSE
)

sc_object <- calculate_pca_sc(
  object = sc_object,
  no_pcs = 30L,
  sparse_svd = FALSE
)
#> Using dense SVD solving on scaled data on 2000 HVG.

sc_object
#> Single cell experiment (Single Cells).
#>   No cells (original): 6881
#>    To keep n: 6881
#>   No genes: 12464
#>   HVG calculated: TRUE
#>   PCA calculated: TRUE
#>   Other embeddings: none
#>   KNN generated: FALSE
#>   Graph generated: FALSE
#>   MAGIC imputed: none
#>   Residual model: none
#>   Stale artefacts: none
```

## Picking k

You do not know `k` in advance, and NMF is non-convex, so a single fit
at a guessed rank tells you very little. Consensus NMF ([Kotliar et al.,
2019](https://elifesciences.org/articles/43803)) answers this by running
the fit many times from different random starts and asking which
programmes keep coming back.

[`nmf_k_sweep_gpu_sc()`](https://bixverse.github.io/bixverse.gpu/reference/nmf_k_sweep_gpu_sc.md)
does that across a range of ranks and reports stability (mean silhouette
of the consensus clusters) against reconstruction error. It keeps no
factors, so a wide range stays cheap in memory.

``` r

sweep_time <- system.time({
  k_sweep <- nmf_k_sweep_gpu_sc(
    object = sc_object,
    k_range = 2:12,
    n_runs = 10L,
    nmf_consensus_params = params_nmf_consensus(density_threshold = 2)
  )
})

k_sweep
#> NmfKSweepResult (consensus NMF k sweep)
#>   Source class:     SingleCells
#>   k range:          2 to 12
#>   No runs per k:    10
#>   Most stable k:    2 (stability = 0.9999)
#> 
#>         k stability best_error median_error consensus_failed n_dropped
#>     <int>     <num>      <num>        <num>           <lgcl>     <int>
#>  1:     2 0.9999020  0.3695226    0.3695333            FALSE         0
#>  2:     3 0.9998209  0.3529078    0.3529104            FALSE         0
#>  3:     4 0.9985985  0.3429554    0.3429623            FALSE         0
#>  4:     5 0.8979502  0.3362686    0.3365021            FALSE         0
#>  5:     6 0.9954528  0.3297760    0.3298237            FALSE         0
#>  6:     7 0.9577386  0.3257433    0.3258173            FALSE         0
#>  7:     8 0.7974864  0.3229410    0.3231158            FALSE         0
#>  8:     9 0.8605245  0.3205568    0.3206073            FALSE         0
#>  9:    10 0.7848963  0.3182429    0.3190728            FALSE         0
#> 10:    11 0.6931589  0.3162440    0.3169038            FALSE         0
#> 11:    12 0.8460070  0.3143484    0.3146916            FALSE         0
#>     n_empty_clusters n_converged
#>                <int>       <int>
#>  1:                0          10
#>  2:                0          10
#>  3:                0          10
#>  4:                0          10
#>  5:                0          10
#>  6:                0          10
#>  7:                0          10
#>  8:                0          10
#>  9:                0          10
#> 10:                0          10
#> 11:                0          10
```

``` r

plot(k_sweep)
```

![](gpu_nmf_files/figure-html/nmf-k-sweep-plot-1.png)

Consensus NMF k sweep on the CD34 cells.

The rule of thumb is to take the last `k` before stability falls away,
while the error curve is still coming down. Error always falls with `k`,
so it never picks a rank on its own; stability is what stops you.

Do not just read off the most stable row. Low ranks are trivially
stable, since two components are hard to disagree about, and the header
will happily tell you `k = 2`. What you want is the last rank that still
holds up. Here stability sits near 1 through `k = 4`, dips at 5,
recovers at 6 and 7, then falls away from 8 onward and does not come
back. Error is still dropping at 7, so that is where we fit.

A note on `density_threshold = 2`. The filter drops components sitting
in a sparse neighbourhood, and 2 is the cosine ceiling, so that switches
it off. With 10 restarts it has very little to work with, and a run that
drops below `k` survivors errors out rather than quietly returning
something worse. Turn it back on once you are running 50 or more
restarts.

## Fitting at the chosen k

``` r

nmf_res <- consensus_nmf_gpu_sc(
  object = sc_object,
  k = 7L,
  n_runs = 20L,
  nmf_consensus_params = params_nmf_consensus(density_threshold = 2)
)

nmf_res
#> ConsensusNmfResult (consensus HALS NMF)
#>   Source class:     SingleCells
#>   No genes:         2000
#>   No cells:         6881
#>   No components:    7
#>   No runs:          20
#>   Stability:        0.9023
#>   Relative error:   0.3258
#>   Dropped:          0 / 140 components
#>   Preprocessing:    none
```

[`get_stability()`](https://bixverse.github.io/bixverse/reference/get_stability.html)
gives you the diagnostics behind the fit: the mean silhouette, the
relative reconstruction errors, and a row per pooled component recording
where it landed.

``` r

nmf_diag <- get_stability(nmf_res)

nmf_diag$stability
#> [1] 0.9022598

nmf_diag$cluster_sizes
#>    cluster     n
#>      <int> <int>
#> 1:       1    17
#> 2:       2    20
#> 3:       3    20
#> 4:       4    21
#> 5:       5    20
#> 6:       6    20
#> 7:       7    22
```

With 20 restarts, a cluster of 20 is a programme every run found. A thin
one is a programme only some initialisations saw, and it is worth a
squint before you build a story on it.

To read off what a programme is, rank the genes by their loading in `W`:

``` r

w_mat <- get_w(nmf_res)

top_genes <- lapply(colnames(w_mat), \(comp) {
  names(sort(w_mat[, comp], decreasing = TRUE))[1:10]
})
names(top_genes) <- colnames(w_mat)

top_genes[1:3]
#> $comp_01
#>  [1] "NEGR1"      "MED13L"     "TCF4"       "AFF3"       "MIR181A1HG"
#>  [6] "PLCB1"      "FCHSD2"     "IGLL1"      "GAB2"       "SDK2"      
#> 
#> $comp_02
#>  [1] "MIR924HG"  "TUBA1B"    "DIAPH3"    "TUBB"      "ATAD2"     "CENPP"    
#>  [7] "H2AFZ"     "BRIP1"     "HMGB2"     "LINC01572"
#> 
#> $comp_03
#>  [1] "MPO"    "LRMDA"  "ATP8B4" "FNDC3B" "KCNQ5"  "ZEB2"   "PLCB1"  "AZU1"  
#>  [9] "FHIT"   "DIAPH2"
```

`H` is `k x cells`, so the activations drop straight onto an embedding
or into the obs table.

``` r

h_mat <- get_h(nmf_res)

dim(h_mat)
#> [1]    7 6881

round(h_mat[1:3, 1:4], 3)
#>         cd34_multiome_rep1#AAACAGCCACTCGCTC-1
#> comp_01                                 0.307
#> comp_02                                 8.563
#> comp_03                                 5.210
#>         cd34_multiome_rep1#AAACAGCCACTGACCG-1
#> comp_01                                 7.769
#> comp_02                                 3.437
#> comp_03                                15.971
#>         cd34_multiome_rep1#AAACAGCCATAATCAC-1
#> comp_01                                 0.000
#> comp_02                                 1.223
#> comp_03                                 1.356
#>         cd34_multiome_rep1#AAACATGCAAATTCGT-1
#> comp_01                                 3.230
#> comp_02                                 0.000
#> comp_03                                 1.062
```

## CPU versus GPU

The honest comparison. Both solvers run the same HALS, the same number
of restarts and the same host-side consensus step, so the only thing
that differs is where the linear algebra happens.

``` r

gpu_time <- system.time({
  gpu_fit <- consensus_nmf_gpu_sc(
    object = sc_object,
    k = 7L,
    n_runs = 20L,
    nmf_consensus_params = params_nmf_consensus(density_threshold = 2),
    seed = 42L,
    .verbose = TRUE
  )
})

cpu_time <- system.time({
  cpu_fit <- consensus_nmf_sc(
    object = sc_object,
    k = 7L,
    n_runs = 20L,
    nmf_consensus_params = params_nmf_consensus(density_threshold = 2),
    seed = 42L,
    .verbose = TRUE
  )
})

data.table(
  version = c("CPU", "GPU"),
  seconds = round(c(cpu_time[["elapsed"]], gpu_time[["elapsed"]]), 2)
)[, speed_up := round(seconds[1] / seconds, 2)][]
#>    version seconds speed_up
#>     <char>   <num>    <num>
#> 1:     CPU    1.17     1.00
#> 2:     GPU    5.59     0.21
```

Do the two agree? Not bit for bit, and they cannot: f32 GEMM on the
device reduces in a different order than the CPU path, and NMF is
non-convex, so tiny differences early can send a restart to a different
local optimum. What has to match is the answer.

``` r

data.table(
  version = c("CPU", "GPU"),
  rel_error = round(c(cpu_fit$rel_error, gpu_fit$rel_error), 5),
  stability = round(c(cpu_fit$stability, gpu_fit$stability), 4)
)
#>    version rel_error stability
#>     <char>     <num>     <num>
#> 1:     CPU   0.32578    0.9022
#> 2:     GPU   0.32578    0.9023
```

The CPU wins here, and clearly. Its restarts run across cores and share
their passes over the counts; on the GPU they run one after the other on
a single device. The k sweep doesn’t rescue it either: on these cells
the CPU is faster there as well. We haven’t measured where, or if,
larger data flips this.

## Meta cells

Everything above dispatches on `MetaCells` too, with the same generics.
Meta cells are the path where consensus NMF is genuinely affordable,
since a few thousand aggregates instead of a few hundred thousand cells
makes `n_runs = 50` unremarkable. See the [SEACells
vignette](https://bixverse.github.io/bixverse.gpu/articles/gpu_metacells.md)
for getting there.

``` r

mc_sweep <- nmf_k_sweep_gpu_sc(
  object = mc_object,
  k_range = 2:12,
  n_runs = 20L
)

mc_nmf <- consensus_nmf_gpu_sc(
  object = mc_object,
  k = 6L,
  n_runs = 20L
)
```

## What is next

Sharing passes between restarts on the device, as the CPU solver does,
is the obvious gap. After that comes the consensus step: the pooling and
the k-means start showing up in the profile at large `n_runs`, and
clustering in cell space (`consensus_target = "w"`) is the pathological
case: it pools a dense `(k * n_runs) x n_cells` matrix and runs an
exhaustive cosine search over it. That one is worth porting.

The rank cap at 128 is a workgroup-tiering limit rather than anything
fundamental. It has not bitten in practice, since a 128-programme
factorisation of single cell data is well past interpretable, but it is
there.
