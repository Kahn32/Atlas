from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import AtlasJetDataset, TRACK_FEATURES
from .model import AuxJetTransformer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for_training() -> torch.device:
    requested = os.environ.get("ATLAS_AUX_DEVICE")
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_pairs(vertex: torch.Tensor, mask: torch.Tensor, max_pairs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid unordered track pairs and their common-truth-vertex targets."""
    batch, tracks = vertex.shape
    all_pairs = torch.triu_indices(tracks, tracks, offset=1, device=vertex.device).T
    if len(all_pairs) > max_pairs:
        all_pairs = all_pairs[torch.randperm(len(all_pairs), device=vertex.device)[:max_pairs]]
    pairs = all_pairs.unsqueeze(0).expand(batch, -1, -1)
    batch_idx = torch.arange(batch, device=vertex.device)[:, None]
    a, b = pairs[..., 0], pairs[..., 1]
    pair_mask = mask[batch_idx, a] & mask[batch_idx, b]
    # Vertex 0 (primary vertex) is a genuine common vertex; padded tracks are masked.
    target = (vertex[batch_idx, a] == vertex[batch_idx, b]).float()
    return pairs, target, pair_mask


def build_model(config: dict) -> AuxJetTransformer:
    return AuxJetTransformer(n_features=len(TRACK_FEATURES), **config["model"])


def run_training(config: dict, auxiliary: bool, output: str | Path) -> Path:
    seed_everything(config["seed"])
    device = device_for_training()
    data_cfg, train_cfg = config["data"], config["training"]
    datasets = {split: AtlasJetDataset(data_cfg["path"], split, data_cfg["max_tracks"])
                for split in ("train", "val")}
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {
        split: DataLoader(ds, batch_size=data_cfg["batch_size"], shuffle=split == "train",
                          num_workers=data_cfg["num_workers"], generator=generator,
                          persistent_workers=data_cfg["num_workers"] > 0)
        for split, ds in datasets.items()
    }
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"],
                                  weight_decay=train_cfg["weight_decay"])
    flavour_loss, origin_loss = nn.CrossEntropyLoss(), nn.CrossEntropyLoss(ignore_index=-100)
    vertex_loss = nn.BCEWithLogitsLoss(reduction="none")
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(train_cfg["epochs"]):
        row = {"epoch": epoch + 1}
        for split in ("train", "val"):
            model.train(split == "train")
            total, count = 0.0, 0
            for batch in loaders[split]:
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.set_grad_enabled(split == "train"):
                    output_dict = model(batch["features"], batch["mask"])
                    loss = flavour_loss(output_dict["flavour"], batch["flavour"])
                    if auxiliary:
                        loss = loss + train_cfg["origin_weight"] * origin_loss(
                            output_dict["origin"].transpose(1, 2), batch["origin"])
                        pairs, targets, valid = sample_pairs(batch["vertex"], batch["mask"],
                                                             train_cfg["max_vertex_pairs"])
                        raw = vertex_loss(model.vertex_logits(output_dict["tracks"], pairs), targets)
                        loss = loss + train_cfg["vertex_weight"] * (raw * valid).sum() / valid.sum().clamp_min(1)
                    if split == "train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                total += float(loss.detach()) * len(batch["flavour"])
                count += len(batch["flavour"])
            row[f"{split}_loss"] = total / count
        history.append(row)
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(json.dumps(row), flush=True)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "config": config, "auxiliary": auxiliary,
                "history": history}, target)
    return target
