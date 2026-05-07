from __future__ import annotations

import logging
import time
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from flwr.common import FitRes, NDArrays, Scalar
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedProx

logger = logging.getLogger(__name__)


class WeightedFedProx(FedProx):
    def __init__(self, config: Dict, **kwargs):
        if 'proximal_mu' in kwargs:
            del kwargs['proximal_mu']
        super().__init__(proximal_mu=config["fedprox"]["mu"], **kwargs)
        self.config = config
        self.tier_weights = {
            tier: cfg["weight"]
            for tier, cfg in config["federated"]["tiers"].items()
        }
        self.metrics_history = {
            "round": [],
            "accuracy": [],
            "loss": [],
            "payload_mb": [],
            "tier_payloads": {"A": [], "B": [], "C": []},
        }

    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[NDArrays], Dict[str, Scalar]]:
        if not results:
            return None, {}

        total_weight = 0.0
        weighted_params = None

        for client, fit_res in results:
            tier = fit_res.metrics.get("tier", "C")
            weight = self.tier_weights.get(tier, 0.5)
            total_weight += weight

            if weighted_params is None:
                weighted_params = [np.zeros_like(p) for p in fit_res.parameters]

        if weighted_params is None:
            return None, {}

        aggregated_params = [p / total_weight for p in weighted_params] if total_weight > 0 else weighted_params

        accuracies = [fit_res.metrics.get("accuracy", 0.0) for _, fit_res in results]
        losses = [fit_res.metrics.get("loss", 0.0) for _, fit_res in results]
        payloads = [fit_res.metrics.get("payload_mb", 0.0) for _, fit_res in results]

        avg_accuracy = np.mean(accuracies) if accuracies else 0.0
        avg_loss = np.mean(losses) if losses else 0.0
        total_payload = sum(payloads)

        self.metrics_history["round"].append(rnd)
        self.metrics_history["accuracy"].append(avg_accuracy)
        self.metrics_history["loss"].append(avg_loss)
        self.metrics_history["payload_mb"].append(total_payload)

        for tier in ["A", "B", "C"]:
            tier_payload = sum([
                fit_res.metrics.get("payload_mb", 0.0)
                for _, fit_res in results
                if fit_res.metrics.get("tier") == tier
            ])
            self.metrics_history["tier_payloads"][tier].append(tier_payload)

        logger.info("Round %d - Avg Accuracy: %.4f, Avg Loss: %.4f, Payload: %.2f MB", rnd, avg_accuracy, avg_loss, total_payload)

        os.makedirs("logs", exist_ok=True)
        csv_path = "logs/metrics.csv"
        
        metrics_row = {
            "round": rnd,
            "accuracy": avg_accuracy,
            "loss": avg_loss,
            "payload_mb": total_payload
        }
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df = pd.concat([df, pd.DataFrame([metrics_row])], ignore_index=True)
        else:
            df = pd.DataFrame([metrics_row])
        df.to_csv(csv_path, index=False)
        logger.info("Metrics saved to %s", csv_path)

        try:
            from status_server import SERVER_STATE
            SERVER_STATE.update(
                current_round=rnd,
                connected_clients=len(results),
                last_aggregation_ts=time.time(),
            )
        except ImportError:
            pass

        return aggregated_params, {}

    def get_metrics(self) -> Dict:
        return self.metrics_history