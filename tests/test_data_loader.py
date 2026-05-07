from __future__ import annotations

import numpy as np
import pytest
import yaml

from client.data_loader import dirichlet_partition, iid_partition, _stratified_split


@pytest.fixture
def config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def test_dirichlet_partition_shapes():
    labels = np.array([0] * 100 + [1] * 100)
    partitions = dirichlet_partition(labels, num_clients=6, alpha=0.3, seed=42)
    assert len(partitions) == 6
    total = sum(len(p) for p in partitions)
    assert total == len(labels)


def test_iid_partition_sizes():
    partitions = iid_partition(1000, num_clients=6, seed=42)
    assert len(partitions) == 6
    sizes = [len(p) for p in partitions]
    assert max(sizes) - min(sizes) <= 1


def test_stratified_split_ratios():
    labels = np.array([0] * 500 + [1] * 500)
    train, val, test = _stratified_split(labels, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert 0.10 < len(val) / len(labels) < 0.20
    assert 0.10 < len(test) / len(labels) < 0.20


def test_dirichlet_non_iid():
    labels = np.array([0] * 500 + [1] * 500)
    partitions = dirichlet_partition(labels, num_clients=6, alpha=0.1, seed=42)
    ratios = [np.mean(labels[p]) for p in partitions]
    assert max(ratios) - min(ratios) > 0.5