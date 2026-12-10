# Phylogeny accounts for most of what mitogenomes predict about animal bioenergetics and life history

Code and results for the paper "Phylogeny accounts for most of what
mitogenomes predict about animal bioenergetics and life history".

## Abstract

Mitochondrial genomes contain the most widely sequenced animal DNA and encode
core components of the respiratory chain, making them an attractive source of
predictors for animal energetics. In this work, we evaluate how much of what
mitogenomes predict about bioenergetics and life history is merely due to
shared ancestry. Using the Add my Pet collection of life history traits and
Dynamic Energy Budgets, we compare gradient-boosted models on mitogenome and
COI k-mers, as well as on Evo 2 embeddings, with various phylogeny-based
predictive approaches on the Open Tree of Life, under random and
family-blocked cross-validation schemes using identical species and folds.
Mitogenome-driven models under random cross-validation predict life history
traits and bioenergetic parameters with median R² of 0.69 and 0.55,
respectively. However, an intercept-only phylogenetic generalised least
squares (PGLS-λ) model on a publicly available phylogeny outperforms the tuned
mitogenome-driven models on all 21 regression targets under random and on 20
of 21 under family-blocked cross-validation. The same direction holds for
independent collections of life-history traits and of basal metabolic rate. A
phylogenetic tree inferred from the considered mitogenomes performs as well as
the Open Tree of Life. Stacking the sequence-based models on the phylogeny
yields modest improvements (a ΔR² of 0.015 under family-blocked
cross-validation), of which only 0.007 remains once the sequence-encoded
relatedness is accounted for. Divergence times improve phylogenetic
predictions for species without close relatives in the training data (median
ΔR² = 0.03 under family-blocked cross-validation, all 21 targets improved).
The value of mitogenomes as predictors of bioenergetic parameters and life
history traits mainly lies in the shared ancestry they record, which
phylogenetic comparative methods exploit better than data-driven models on
sequence data.

## Layout

```
config.jl, config.py   paths used by all scripts
src/                   shared code (estimators, cross-validation, trees, figure style)
scripts/
  01_data/             data preparation, Evo 2 embeddings
  02_amp_regression/   regression on Add my Pet (AmP), GBM tuning
  03_trees_and_stacking/        tree comparison and stacking
  04_independent_collections/   COMADRE and basal metabolic rate
  05_classification/   classification of typified DEB models (SI)
  06_figures/          figures
data/                  trees, smaller inputs, iTOL annotations for Fig 2a
results/               result CSVs used in the paper
large_data/            the Zenodo archive goes here (not in git)
```

`results/` holds every result used in the paper, so the figures can be
redrawn without refitting any model.

## Setup

Instantiate the Julia 1.11 environment (`julia --project=. -e 'using Pkg;
Pkg.instantiate()'`) and unpack the Zenodo archive
([doi:10.5281/zenodo.25046209](https://doi.org/10.5281/zenodo.25046209)) into
`large_data/`. Run scripts from the repository root.

## Data sources

Add my Pet (accessed 1 October 2025), COMADRE v4.26.4.0, AnAge, Genoud et al.
(2018), Open Tree of Life, TimeTree, NCBI, MitoFish, BOLD and COInr. These
datasets keep their own licences and terms of use.

## Licence

The code is released under the MIT licence (see `LICENSE`).
