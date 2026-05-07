from __future__ import annotations

import logging
import sys
from typing import Dict, Optional

import flwr as fl
import yaml
from flwr.server.strategy import FedAvg

from aggregation import WeightedFedProx
from status_server import SERVER_STATE, start_status_server

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def start_server(
    config: Dict,
    strategy_name: str = "fedprox",
    num_rounds: Optional[int] = None,
) -> None:
    fed_cfg = config["federated"]
    num_rounds = num_rounds or fed_cfg["num_rounds"]
    min_available = fed_cfg["min_available_clients"]
    fraction_fit = fed_cfg["fraction_fit"]
    fraction_evaluate = fed_cfg["fraction_evaluate"]

    SERVER_STATE.update(
        experiment_id="main_fedprox_noniid",
        strategy=strategy_name,
        total_rounds=num_rounds,
    )
    start_status_server(port=8081)

    if strategy_name.lower() == "fedavg":
        strategy = FedAvg(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_available_clients=min_available,
        )
        logger.info("Using FedAvg strategy")
    else:
        strategy = WeightedFedProx(
            config=config,
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_available_clients=min_available,
        )
        logger.info("Using FedProx strategy with mu=%.4f", config["fedprox"]["mu"])

    fl.server.start_server(
        server_address=f"{config['server']['host']}:{config['server']['port']}",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    config = load_config()
    start_server(config, strategy_name="fedprox")


if __name__ == "__main__":
    main()