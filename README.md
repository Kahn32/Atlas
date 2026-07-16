# Auxiliary objectives for jet flavour tagging

GN2 does more than predict whether a jet is a b-, c-, light-, or tau-jet. During training it also
learns where each track came from and which tracks share a vertex. This project asks a narrower
question: **when do those extra training tasks actually improve flavour tagging?**

I train the same small transformer twice. The baseline only predicts jet flavour. The second model
also predicts each track's origin and whether pairs of tracks came from the same vertex. I then
compare the models in bins of track multiplicity and jet transverse momentum.

This is a small ablation study inspired by GN2, not a reproduction of the full ATLAS tagger.

## Data

The project uses the ATLAS [JetSet open dataset](https://opendata.cern.ch/record/atlas-93940). It
contains simulated top-pair events and includes the track-origin and vertex truth labels needed for
the auxiliary tasks. The smallest download has about 5.6 million jets and is not stored in this
repository.

JetClass and the Top Tagging Reference Dataset were considered first, but they do not contain the
truth vertex labels needed for this experiment.

## Setup

Use Python 3.10–3.13. From the repository directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

If `python3.13` is unavailable, use `python3.11` or `python3.12`.

## Try the pipeline without downloading JetSet

The synthetic dataset is only a software check. Its numbers are not physics results.

```bash
atlas-aux make-synthetic data/synthetic.h5
pytest

atlas-aux train configs/smoke.yaml --output outputs/smoke/baseline.pt
atlas-aux train configs/smoke.yaml --auxiliary --output outputs/smoke/auxiliary.pt
atlas-aux compare outputs/smoke/baseline.pt outputs/smoke/auxiliary.pt \
  --output-dir outputs/smoke/comparison
```

This produces:

- `outputs/smoke/comparison/metrics.json`
- `outputs/smoke/comparison/auxiliary_gain_by_regime.png`

To force a particular device, prefix a command with `ATLAS_AUX_DEVICE=cpu`,
`ATLAS_AUX_DEVICE=mps`, or `ATLAS_AUX_DEVICE=cuda`.

## Run the ATLAS experiment

Download `mc-flavtag-ttbar-small.h5` from the
[CERN Open Data page](https://opendata.cern.ch/record/atlas-93940) and save it in `data/`. Check its
layout before training:

```bash
atlas-aux inspect data/mc-flavtag-ttbar-small.h5
```

Then run the two training conditions and compare them:

```bash
atlas-aux train configs/atlas_small.yaml --output outputs/atlas/baseline.pt
atlas-aux train configs/atlas_small.yaml --auxiliary --output outputs/atlas/auxiliary.pt
atlas-aux compare outputs/atlas/baseline.pt outputs/atlas/auxiliary.pt \
  --output-dir outputs/atlas/comparison
```

Both runs use the same model architecture, seed, data split, optimizer, and number of epochs. The
only difference is whether the auxiliary losses are enabled. The comparison reports the change in
macro one-vs-rest ROC AUC with paired bootstrap confidence intervals.

## Limits

- JetSet contains simulated ATLAS events, not collision data.
- The model is much smaller and simpler than GN2.
- One training seed is useful for debugging, but a serious result needs several seeds.
- Track multiplicity and jet momentum are correlated with jet flavour, so per-flavour checks and
  reweighting should be done before making a strong claim.
- The top-pair sample does not fully answer the boosted or overlapping-jet question.
- Pileup should not be used as an analysis axis until a suitable event-level pileup variable is
  confirmed in the released file.

The planned follow-up experiments are in [docs/research_plan.md](docs/research_plan.md).

## References

- ATLAS Collaboration, [Transforming jet flavour tagging at ATLAS](https://arxiv.org/abs/2505.19689),
  *Nature Communications* 17 (2026) 541.
- ATLAS Collaboration, [JetSet open dataset](https://opendata.cern.ch/record/atlas-93940),
  DOI: 10.7483/OPENDATA.ATLAS.QG8W.TO8P.
- [ATLAS open-dataset variable definitions](https://training-dataset-dumper.docs.cern.ch/vars_open/).
