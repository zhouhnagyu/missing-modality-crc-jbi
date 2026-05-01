"""Unit tests for MMRF model.

Run: python -m pytest tests/test_model.py -v
"""
import pytest
import torch
from omegaconf import OmegaConf


@pytest.fixture
def config():
    return OmegaConf.load("configs/default.yaml")


@pytest.fixture
def model(config):
    from models.mmrf import MMRF
    return MMRF(config)


@pytest.fixture
def dummy_features():
    B = 4
    return {
        "path": torch.randn(B, 100, 1024),  # 100 patches
        "rna": torch.randn(B, 2000),
        "prot": torch.randn(B, 1000),
        "clin": torch.randn(B, 10),
    }


def test_full_modality(model, dummy_features):
    """All 4 modalities present. Verify output shapes."""
    mask = torch.ones(4, 4)
    output = model(dummy_features, mask)
    assert output["hazard"].shape == (4, 4)
    assert output["h_fused"].shape == (4, 256)
    assert set(output["task_logits"].keys()) == {"kras", "braf", "nras"}
    assert output["kras_logits"].shape == (4, 2)
    assert output["braf_logits"].shape == (4, 2)
    assert output["nras_logits"].shape == (4, 2)


def test_single_modality(model, dummy_features):
    """Only pathology available."""
    mask = torch.tensor([[1, 0, 0, 0]] * 4, dtype=torch.float)
    features = {"path": dummy_features["path"]}
    output = model(features, mask)
    assert output["hazard"].shape[0] == 4


def test_all_combinations(model, dummy_features):
    """Loop over all 15 non-empty subsets of 4 modalities."""
    modality_names = ["path", "rna", "prot", "clin"]
    for i in range(1, 16):
        mask_vals = [(i >> j) & 1 for j in range(4)]
        mask = torch.tensor([mask_vals] * 4, dtype=torch.float)
        features = {name: dummy_features[name] for j, name in enumerate(modality_names) if mask_vals[j]}
        output = model(features, mask)
        assert output["hazard"].shape[0] == 4, f"Failed for mask {mask_vals}"


def test_gradient_flow(model, dummy_features):
    """Backward pass succeeds, all params have gradients."""
    mask = torch.tensor([
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 1],
        [1, 1, 0, 0],
    ], dtype=torch.float)
    output = model(dummy_features, mask)
    loss = output["hazard"].sum()
    for logits in output["task_logits"].values():
        loss = loss + logits.sum()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"


def test_batch_mixed_missing(model, dummy_features):
    """Different samples have different missing patterns."""
    mask = torch.tensor([
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [1, 1, 0, 1],
    ], dtype=torch.float)
    output = model(dummy_features, mask)
    assert output["hazard"].shape == (4, 4)

