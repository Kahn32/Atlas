import h5py
import torch

from atlas_aux.data import AtlasJetDataset, make_synthetic
from atlas_aux.model import AuxJetTransformer
from atlas_aux.train import sample_pairs


def test_synthetic_round_trip(tmp_path):
    path = tmp_path / "toy.h5"
    make_synthetic(path, n_jets=200, max_tracks=12)
    with h5py.File(path) as handle:
        assert len(handle["jets"]) == 200
        assert handle["tracks"].shape == (200, 12)
    dataset = AtlasJetDataset(path, "train", max_tracks=12)
    item = dataset[0]
    assert item["features"].shape == (12, 14)
    assert item["mask"].sum() >= 2
    assert 0 <= item["flavour"] < 4


def test_model_shapes():
    model = AuxJetTransformer(14, 32, 4, 2, 0.0)
    features = torch.randn(3, 8, 14)
    mask = torch.tensor([[1] * 8, [1] * 5 + [0] * 3, [1] * 2 + [0] * 6], dtype=torch.bool)
    output = model(features, mask)
    assert output["flavour"].shape == (3, 4)
    assert output["origin"].shape == (3, 8, 8)


def test_pair_targets_and_padding_mask():
    vertex = torch.tensor([[0, 0, 1, -100]])
    mask = torch.tensor([[True, True, True, False]])
    pairs, target, valid = sample_pairs(vertex, mask, 20)
    mapping = {tuple(pair.tolist()): (float(y), bool(ok))
               for pair, y, ok in zip(pairs[0], target[0], valid[0])}
    assert mapping[(0, 1)] == (1.0, True)
    assert mapping[(0, 2)] == (0.0, True)
    assert mapping[(0, 3)][1] is False
