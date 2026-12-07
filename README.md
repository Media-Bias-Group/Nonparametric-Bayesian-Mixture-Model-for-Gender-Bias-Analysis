# Dynamic density estimation of gender bias with an AR1-DP Beta mixture

Code for the model in the paper "Structural Gender Bias in News: A Bayesian Nonparametric Mixture Analysis of Female Quote Shares".

The model is a Beta mixture whose weights evolve over time through an autoregressive
Dirichlet process (AR1-DP). It is fitted with an allocation-marginalised Gibbs sampler
and used to estimate the yearly distribution of the female quote share across
region × topic series, and its trend.

## Repository layout

```
model/        the AR1-DP Beta mixture and the script that fits it
  ar1dp_model.py      process, base distribution, shared Gibbs steps
  sampler.py          allocation-marginalised weight update, MarginalizedMixture
  data.py             loads the panel (or a simulated dataset) into the per-year layout
  monitoring.py       scalar summaries recorded for convergence diagnostics
  run_model.py        fits independent, resumable chains in parallel
  config.json         settings of the production run
```

Generated output goes to `results/` and is not part of the repository.

## Setup

Requires Python ≥ 3.12.

```sh
uv sync            # or install the dependencies in pyproject.toml with pip
```

Run all commands from the repository root with `python -m ...`.

## Data

The analysis uses the region × topic × year panel `data/data.json`, with
one record per region, topic and year (fields `country`, `topic_ID`, `year`,
`sourcesFemaleShare`). The data cannot be shared, so the `data/` folder is not included.

## Fitting the model

This fits four chains of 225,000 iterations each (25,000 warm-up),
about three hours per chain on one core:

```sh
python -m model.run_model
```

Chains run single-threaded; seeds are fixed in the configuration, so
results are reproducible on the same platform and library versions.
