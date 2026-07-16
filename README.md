# Where Do Auxiliary Objectives Help in Jet Flavour Tagging?

This repository tests whether GN2-style physics supervision helps jet flavour classification
uniformly, or mostly in difficult regimes. It trains the **same compact transformer** in two
conditions:

1. jet flavour loss only;
2. jet flavour + track-origin + common-vertex pair losses.

The comparison is made on the same held-out jets and reported in bins of track multiplicity and
jet transverse momentum, with paired bootstrap 95% confidence intervals. It is an ablation study,
not a GN2 reproduction or an ATLAS performance claim.

## Why this version of the question

The original idea proposed JetClass or the Top Tagging Reference Dataset. Neither is suitable for
the stated experiment: Top Tagging contains only constituent four-vectors, JetClass has no truth
track-to-vertex assignment, and JetClass explicitly omits pileup. In 2025 ATLAS released
[JetSet](https://opendata.cern.ch/record/atlas-93940), a simulated `ttbar` sample made for GN2-style
flavour tagging. It includes the necessary truth targets:

- `ftagTruthOriginLabel`: pileup, fake, prompt, b-hadron, cascade-c, c-hadron, tau, other secondary;
- `ftagTruthVertexIndex`: common production-vertex assignment, with nearby vertices merged;
- b/c/light/tau jet labels and reconstructed track/jet features.

This makes the experiment much closer to the actual ATLAS question. The small file is still about
5.6 million jets, so it is not committed here.

## Quick start

Use Python 3.10–3.13 (PyTorch does not yet support the Python 3.14 interpreter bundled on some new
systems).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# Test the complete workflow on explicitly non-physical toy data.
atlas-aux make-synthetic data/synthetic.h5
pytest
atlas-aux train configs/smoke.yaml --output outputs/smoke/baseline.pt
atlas-aux train configs/smoke.yaml --auxiliary --output outputs/smoke/auxiliary.pt
atlas-aux compare outputs/smoke/baseline.pt outputs/smoke/auxiliary.pt \
  --output-dir outputs/smoke/comparison
```

Set `ATLAS_AUX_DEVICE=cpu` (or `cuda`, `mps`) to override automatic accelerator selection.

Toy results only verify plumbing and must never be quoted as a physics result.

## Running on ATLAS JetSet

1. Download `mc-flavtag-ttbar-small.h5` from the
   [CERN Open Data record](https://opendata.cern.ch/record/atlas-93940) into `data/`.
2. Confirm the release schema before spending GPU time:

   ```bash
   atlas-aux inspect data/mc-flavtag-ttbar-small.h5
   ```

3. Run the matched ablation:

   ```bash
   atlas-aux train configs/atlas_small.yaml --output outputs/atlas/baseline.pt
   atlas-aux train configs/atlas_small.yaml --auxiliary --output outputs/atlas/auxiliary.pt
   atlas-aux compare outputs/atlas/baseline.pt outputs/atlas/auxiliary.pt \
     --output-dir outputs/atlas/comparison
   ```

The final artifacts are `metrics.json` and `auxiliary_gain_by_regime.png`.

## Experimental contract

- Same architecture, initialization seed, event-level split, optimizer, and number of epochs.
- The only intervention is whether auxiliary losses contribute gradients.
- Primary metric: macro one-vs-rest ROC AUC delta in each bin. Accuracy is avoided because class
  imbalance makes it weak for flavour tagging.
- Uncertainty: paired jet-level bootstrap. A publishable follow-up should bootstrap by event, run
  at least 5 training seeds, and report b- and c-tag rejection at fixed signal efficiencies.
- Bins are fixed before examining results. Bins with fewer than 100 jets are suppressed.

## Important caveats and next upgrades

- JetSet is ATLAS full-simulation Monte Carlo, not collision data. Truth labels exist only in MC.
- This network is deliberately much smaller and its preprocessing simpler than GN2/Salt.
- The released `ttbar` subset mainly covers ordinary resolved jets. It cannot by itself answer the
  boosted/overlapping topology question; that needs the public high-pT `Z'` component or another
  appropriately labelled sample.
- Track multiplicity and pT are correlated with flavour. Before interpreting a bin delta causally,
  repeat the analysis with flavour-stratified bins or reweight each flavour to common kinematics.
- Pileup should only become a study axis after verifying a defensible event-level pileup measure in
  the release. A track's truth origin is a training target, not a safe proxy for event pileup.
- The most informative next ablation is `origin only` vs `vertex only` vs `both`, across 5 seeds.

## References

- ATLAS Collaboration, “Transforming jet flavour tagging at ATLAS,” *Nature Communications* 17
  (2026) 541, [arXiv:2505.19689](https://arxiv.org/abs/2505.19689).
- ATLAS Collaboration, “ATLAS ttbar simulation for ML-based jet flavour tagging (JetSet),”
  [DOI:10.7483/OPENDATA.ATLAS.QG8W.TO8P](https://opendata.cern.ch/record/atlas-93940).
- [ATLAS open-dataset variable definitions](https://training-dataset-dumper.docs.cern.ch/vars_open/).
