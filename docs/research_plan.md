# Research plan

## Claim under test

Physics-informed auxiliary supervision changes the learned representation in ways that improve
flavour discrimination more in some reconstruction regimes than others. The null is a flat zero
auxiliary-minus-baseline performance difference across predeclared bins.

## Minimum credible experiment

Train five paired seeds for baseline and combined auxiliary supervision. For every seed, retain an
event-disjoint test set and compute class-specific one-vs-rest AUC plus light- and c-jet rejection
at 70% b efficiency. Estimate the performance delta in each multiplicity and pT bin. Report the
mean across seeds and two uncertainty components: paired event-bootstrap statistical uncertainty
and seed-to-seed training variation.

The current code implements the first-seed macro-AUC stage. This is enough to validate the pipeline
and discover effect sizes, but not enough for a research claim.

## Ablation matrix

| Run | Flavour | Origin | Vertex | Purpose |
|---|---:|---:|---:|---|
| baseline | yes | no | no | control |
| origin | yes | yes | no | isolate process supervision |
| vertex | yes | no | yes | isolate topology supervision |
| combined | yes | yes | yes | GN2-style multitask condition |
| shuffled auxiliary | yes | shuffled | shuffled | test regularization vs physics information |

The shuffled-label control is critical: if it helps as much as correct physics labels, the effect is
generic optimization/regularization rather than learned physical structure.

## Interpretation guardrails

Do not say auxiliary objectives “help low multiplicity” merely because one bin has a larger point
estimate. Require a stable ordering across seeds and confidence intervals, check per-flavour
composition, and verify that the conclusion survives reasonable bin changes. Negative deltas are a
real result: multitask interference may identify regimes where the auxiliary weighting is harmful.

## Meeting-ready output

One main plot should show auxiliary-minus-baseline performance with uncertainty, a horizontal zero
line, jet counts, and predeclared bins. The accompanying paragraph should state the largest and
smallest effects numerically, whether intervals exclude zero, and all simulation/model caveats.

