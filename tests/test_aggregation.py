from __future__ import annotations

import numpy as np
import pytest
import yaml
from flwr.common import FitRes, Parameters, Status, Code
from flwr.common.typing import NDArrays
from flwr.server.client_proxy import ClientProxy

from server.aggregation import WeightedFedProx


class MockClient(ClientProxy):
    def __init__(self, cid: str):
        super().__init__(cid)

    def get_parameters(self, config):
        pass

    def fit(self, parameters, config):
        pass

    def evaluate(self, parameters, config):
        pass

    def get_properties(self, config):
        return {}

    def reconnect(self, timeout):
        pass


def create_mock_fit_res(weights: NDArrays, metrics: dict) -> FitRes:
    return FitRes(
        parameters=Parameters(tensors=[], tensor_type=""),
        num_examples=100,
        metrics=metrics,
        status=Status(code=Code.OK, message="Success"),
    )


@pytest.fixture
def config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def test_weighted_fedprox_aggregation(config):
    strategy = WeightedFedProx(config=config, min_available_clients=2)

    weights_a = [np.ones((5, 5)), np.ones(5)]
    weights_b = [np.ones((5, 5)) * 2, np.ones(5) * 2]

    results = [
        (MockClient("0"), create_mock_fit_res(weights_a, {"tier": "A", "accuracy": 0.9})),
        (MockClient("1"), create_mock_fit_res(weights_b, {"tier": "B", "accuracy": 0.8})),
    ]

    aggregated, _ = strategy.aggregate_fit(1, results, [])

    assert aggregated is not None
    
    metrics = strategy.get_metrics()
    assert len(metrics["round"]) == 1
    assert abs(metrics["accuracy"][0] - 0.85) < 0.01


def test_metrics_tracking(config):
    strategy = WeightedFedProx(config=config, min_available_clients=2)

    weights_a = [np.ones((5, 5)), np.ones(5)]
    results = [(MockClient("0"), create_mock_fit_res(weights_a, {"tier": "A", "accuracy": 0.9, "payload_mb": 0.5}))]

    strategy.aggregate_fit(1, results, [])

    metrics = strategy.get_metrics()
    assert len(metrics["round"]) == 1
    assert metrics["accuracy"][0] == 0.9
    assert metrics["payload_mb"][0] == 0.5
    assert len(metrics["tier_payloads"]["A"]) == 1