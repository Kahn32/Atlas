from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import AtlasJetDataset
from .train import build_model, device_for_training, seed_everything

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.inference_mode()
def predict(checkpoint: str | Path) -> dict[str, np.ndarray]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    seed_everything(config["seed"])
    device = device_for_training()
    model = build_model(config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    cfg = config["data"]
    dataset = AtlasJetDataset(cfg["path"], "test", cfg["max_tracks"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    collected: dict[str, list[np.ndarray]] = {key: [] for key in ("prob", "label", "pt_gev", "n_tracks", "index")}
    for batch in loader:
        logits = model(batch["features"].to(device), batch["mask"].to(device))["flavour"]
        collected["prob"].append(logits.softmax(-1).cpu().numpy())
        for key in ("label", "pt_gev", "n_tracks", "index"):
            source = "flavour" if key == "label" else key
            collected[key].append(batch[source].numpy())
    return {key: np.concatenate(value) for key, value in collected.items()}


def macro_ovr_auc(label: np.ndarray, prob: np.ndarray) -> float:
    present = np.unique(label)
    aucs = [roc_auc_score(label == cls, prob[:, cls]) for cls in present
            if np.any(label != cls) and np.any(label == cls)]
    return float(np.mean(aucs)) if aucs else float("nan")


def _bootstrap_delta(label: np.ndarray, base: np.ndarray, aux: np.ndarray, samples: int,
                     rng: np.random.Generator) -> tuple[float, float, float]:
    observed = macro_ovr_auc(label, aux) - macro_ovr_auc(label, base)
    values = []
    for _ in range(samples):
        draw = rng.integers(0, len(label), len(label))
        try:
            values.append(macro_ovr_auc(label[draw], aux[draw]) - macro_ovr_auc(label[draw], base[draw]))
        except ValueError:
            continue
    low, high = np.quantile(values, [0.025, 0.975]) if values else (np.nan, np.nan)
    return observed, float(low), float(high)


def compare(base_path: str | Path, aux_path: str | Path, output_dir: str | Path) -> Path:
    base, aux = predict(base_path), predict(aux_path)
    if not np.array_equal(base["index"], aux["index"]):
        raise ValueError("Checkpoints do not evaluate the exact same held-out jets")
    saved = torch.load(aux_path, map_location="cpu", weights_only=False)
    cfg = saved["config"]["evaluation"]
    rng = np.random.default_rng(saved["config"]["seed"])
    studies = {"track multiplicity": (base["n_tracks"], cfg["multiplicity_bins"]),
               "jet pT [GeV]": (base["pt_gev"], cfg["pt_bins_gev"])}
    results = {"metric": "macro one-vs-rest ROC AUC", "bins": {}}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, (name, (values, edges)) in zip(axes, studies.items()):
        rows = []
        for left, right in zip(edges[:-1], edges[1:]):
            select = (values >= left) & (values < right)
            if select.sum() < 100:
                rows.append({"low": left, "high": right, "n": int(select.sum()), "delta": None})
                continue
            delta, low, high = _bootstrap_delta(base["label"][select], base["prob"][select],
                                                aux["prob"][select], cfg["bootstrap_samples"], rng)
            rows.append({"low": left, "high": right, "n": int(select.sum()),
                         "delta": delta, "ci_low": low, "ci_high": high})
        results["bins"][name] = rows
        valid = [row for row in rows if row["delta"] is not None]
        if not valid:
            axis.text(0.5, 0.5, "No bins contain ≥100 jets", ha="center", va="center",
                      transform=axis.transAxes)
            axis.set_xlabel(name)
            axis.set_ylabel("Auxiliary − baseline macro AUC")
            continue
        x = np.arange(len(valid))
        y = np.array([row["delta"] for row in valid])
        err = np.array([[row["delta"] - row["ci_low"] for row in valid],
                        [row["ci_high"] - row["delta"] for row in valid]])
        axis.errorbar(x, y, yerr=err, marker="o", capsize=3)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, [f"{r['low']}–{r['high']}" for r in valid], rotation=35, ha="right")
        axis.set_xlabel(name)
        axis.set_ylabel("Auxiliary − baseline macro AUC")
    fig.suptitle("Where do physics-informed auxiliary objectives help?")
    fig.savefig(output_dir / "auxiliary_gain_by_regime.png", dpi=180)
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return output_dir / "metrics.json"
