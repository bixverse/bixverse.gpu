# Pull the meta cell counts for an NMF run

All four `MetaCells` methods slice the counts the same way.

## Usage

``` r
.mc_nmf_counts(object, sel)
```

## Arguments

- object:

  `MetaCells` class from `bixverse`.

- sel:

  List. Output of `bixverse:::.resolve_mc_nmf_selection()`.

## Value

A named list with `data`, `data_2`, `indptr`, `indices`, `cs_type`,
`nrow` and `ncol`, ready for the Rust bindings.
