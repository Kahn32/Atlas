from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

TRACK_FEATURES = (
    "d0", "z0SinTheta", "d0Uncertainty", "z0SinThetaUncertainty", "pt",
    "qOverP", "theta", "deta", "dphi", "ptfrac", "numberOfPixelHits",
    "numberOfSCTHits", "numberOfPixelSharedHits", "numberOfSCTSharedHits",
)
JET_LABEL = "HadronConeExclTruthLabelID"
ORIGIN_LABEL = "ftagTruthOriginLabel"
VERTEX_LABEL = "ftagTruthVertexIndex"
FLAVOUR_MAP = {0: 0, 4: 1, 5: 2, 15: 3}


def _field(array: np.ndarray, name: str) -> np.ndarray:
    if array.dtype.names is None or name not in array.dtype.names:
        raise KeyError(f"Required field {name!r} not found. Run `atlas-aux inspect FILE`.")
    return np.asarray(array[name])


class AtlasJetDataset(Dataset[dict[str, torch.Tensor]]):
    """Lazy reader for the compound `jets` array in ATLAS JetSet HDF5 files."""

    def __init__(self, path: str | Path, split: str, max_tracks: int = 40):
        self.path = str(path)
        self.split = split
        self.max_tracks = max_tracks
        self._handle: h5py.File | None = None
        with h5py.File(self.path, "r") as handle:
            if "jets" not in handle or "tracks" not in handle:
                raise KeyError("Expected top-level `jets` and `tracks` datasets; inspect the schema first")
            jets, tracks = handle["jets"], handle["tracks"]
            jet_required = {"pt", "eventNumber", JET_LABEL}
            track_required = set(TRACK_FEATURES) | {"valid", ORIGIN_LABEL, VERTEX_LABEL}
            missing = (jet_required - set(jets.dtype.names or ())) | (track_required - set(tracks.dtype.names or ()))
            if missing:
                raise KeyError(f"JetSet schema is missing fields: {sorted(missing)}")
            if len(jets) != len(tracks):
                raise ValueError("The `jets` and `tracks` datasets must be row-aligned")
            event = np.asarray(jets["eventNumber"])
            label = np.asarray(jets[JET_LABEL])
            # Event-level hashing prevents jets from the same event leaking across splits.
            bucket = np.mod(event.astype(np.uint64) * np.uint64(11400714819323198485), 100)
            masks = {"train": bucket < 70, "val": (bucket >= 70) & (bucket < 85), "test": bucket >= 85}
            masks[split] &= np.isin(label, list(FLAVOUR_MAP))
            self.indices = np.flatnonzero(masks[split])

    def _datasets(self) -> tuple[h5py.Dataset, h5py.Dataset]:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle["jets"], self._handle["tracks"]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        jets, tracks = self._datasets()
        index = int(self.indices[item])
        jet, track = jets[index], tracks[index]
        valid = np.asarray(track["valid"][: self.max_tracks], dtype=bool)
        features = np.stack(
            [np.asarray(track[name][: self.max_tracks], dtype=np.float32) for name in TRACK_FEATURES],
            axis=-1,
        )
        features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        # Stable, invertible-ish compression for long-tailed detector quantities.
        features = np.sign(features) * np.log1p(np.abs(features))
        origin = np.asarray(track[ORIGIN_LABEL][: self.max_tracks], dtype=np.int64)
        vertex = np.asarray(track[VERTEX_LABEL][: self.max_tracks], dtype=np.int64)
        features[~valid] = 0
        origin[~valid] = -100
        vertex[~valid] = -100
        return {
            "features": torch.from_numpy(features),
            "mask": torch.from_numpy(valid),
            "flavour": torch.tensor(FLAVOUR_MAP[int(jet[JET_LABEL])]),
            "origin": torch.from_numpy(origin),
            "vertex": torch.from_numpy(vertex),
            "pt_gev": torch.tensor(float(jet["pt"]) / 1_000.0),
            "n_tracks": torch.tensor(int(valid.sum())),
            "index": torch.tensor(index),
        }


def make_synthetic(path: str | Path, n_jets: int = 3000, max_tracks: int = 24, seed: int = 7) -> None:
    """Create a correlated toy sample for plumbing tests, never for physics claims."""
    rng = np.random.default_rng(seed)
    jet_fields = [("pt", "f4"), ("eventNumber", "u8"), (JET_LABEL, "i4")]
    track_fields: list[tuple[Any, ...]] = [(name, "f4") for name in TRACK_FEATURES]
    track_fields += [("valid", "?"), (ORIGIN_LABEL, "i4"), (VERTEX_LABEL, "i4")]
    jets = np.zeros(n_jets, dtype=np.dtype(jet_fields))
    tracks = np.zeros((n_jets, max_tracks), dtype=np.dtype(track_fields))
    labels = rng.choice([0, 4, 5, 15], n_jets, p=[0.45, 0.2, 0.3, 0.05])
    jets[JET_LABEL], jets["eventNumber"] = labels, np.arange(n_jets)
    jets["pt"] = rng.uniform(20_000, 400_000, n_jets)
    for i, label in enumerate(labels):
        n = int(np.clip(rng.poisson({0: 7, 4: 11, 5: 15, 15: 9}[label]), 2, max_tracks))
        tracks["valid"][i, :n] = True
        displaced_p = {0: 0.04, 4: 0.25, 5: 0.4, 15: 0.18}[label]
        displaced = rng.random(n) < displaced_p
        tracks[ORIGIN_LABEL][i, :n] = np.where(displaced, 3 if label == 5 else 5, 2)
        tracks[VERTEX_LABEL][i, :n] = np.where(displaced, 1 + rng.integers(0, 2, n), 0)
        for name in TRACK_FEATURES:
            tracks[name][i, :n] = rng.normal(0, 1, n)
        tracks["d0"][i, :n] += displaced * rng.normal(3, 0.7, n)
        tracks["z0SinTheta"][i, :n] += displaced * rng.normal(2, 0.7, n)
        jets["pt"][i] = max(jets["pt"][i], 20_000)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("jets", data=jets, compression="gzip")
        handle.create_dataset("tracks", data=tracks, compression="gzip")
