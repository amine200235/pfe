from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import torch
import torch.nn as nn
from flwr.common import NDArrays, Scalar

from compression import compress, decompress, estimate_payload_mb
from data_loader import get_client_dataloaders, set_global_seed
from model import build_model, get_model_parameters, set_model_parameters
from privacy import apply_dp

warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

logger = logging.getLogger(__name__)


class AdaptiveFLClient(fl.client.NumPyClient):
    def __init__(self, config: Dict, client_id: int) -> None:
        self.config = config
        self.client_id = client_id

        set_global_seed(config["seed"] + client_id)

        fed_cfg = config["federated"]
        tiers_cfg = fed_cfg["tiers"]
        tier = self._resolve_tier()

        self.tier = tier
        self.local_epochs = tiers_cfg[tier]["local_epochs"]
        self.batch_size = tiers_cfg[tier]["batch_size"]
        self.learning_rate = tiers_cfg[tier]["learning_rate"]
        self.use_compression = tiers_cfg[tier]["compression"]
        self.prune_ratio = tiers_cfg[tier]["prune_ratio"]
        self.tier_weight = tiers_cfg[tier]["weight"]

        self.iid = False
        self.train_loader, self.val_loader, self.test_loader, self.num_train_samples = get_client_dataloaders(
            config, client_id, iid=self.iid
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(config).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self.dp_enabled = config.get("privacy", {}).get("enabled", False)
        self.dp_clip_norm = config.get("privacy", {}).get("clip_norm", 1.0)
        self.dp_noise_sigma = config.get("privacy", {}).get("noise_sigma", 0.5)

        self.payload_size_mb = 0.0
        self.start_time = time.time()

        logger.info(
            "Client %d (%s) ready: epochs=%d batch=%d lr=%.5f compression=%s prune=%.2f samples=%d DP=%s",
            client_id, tier, self.local_epochs, self.batch_size, self.learning_rate,
            self.use_compression, self.prune_ratio, self.num_train_samples,
            "enabled" if self.dp_enabled else "disabled",
        )

    def _resolve_tier(self) -> str:
        cursor = 0
        for tier_name, tier_cfg in self.config["federated"]["tiers"].items():
            if self.client_id < cursor + tier_cfg["count"]:
                return tier_name
            cursor += tier_cfg["count"]
        raise ValueError(f"client_id {self.client_id} does not match any tier")

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return [p.cpu().numpy() for p in get_model_parameters(self.model)]

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_model_parameters(self.model, [torch.from_numpy(p).to(self.device) for p in parameters])

        global_params = [p.clone().detach() for p in self.model.parameters()]

        self.model.train()
        total_loss = 0.0

        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(self.train_loader)
            total_loss += avg_loss
            logger.info("Client %d - Epoch %d: Loss = %.4f", self.client_id, epoch + 1, avg_loss)

        current_params = list(self.model.parameters())
        deltas = [cur - glob for cur, glob in zip(current_params, global_params)]

        if self.dp_enabled:
            logger.info("Client %d - Applying Differential Privacy (sigma=%.2f, clip=%.2f)", 
                        self.client_id, self.dp_noise_sigma, self.dp_clip_norm)
            deltas = apply_dp(
                deltas,
                enabled=True,
                clip_norm=self.dp_clip_norm,
                noise_sigma=self.dp_noise_sigma,
                seed=self.config["seed"] + self.client_id
            )

        if self.use_compression:
            payload = compress(deltas, prune_ratio=self.prune_ratio, quantize=True)
            self.payload_size_mb = estimate_payload_mb(deltas, self.prune_ratio, quantize=True)
            shapes = [tuple(delta.shape) for delta in deltas]
            reconstructed_deltas = decompress(payload, shapes, quantized=True)
            updated_params = [glob + delta for glob, delta in zip(global_params, reconstructed_deltas)]
            logger.info("Client %d - Compression applied, payload=%.2f MB", self.client_id, self.payload_size_mb)
        else:
            updated_params = current_params
            self.payload_size_mb = estimate_payload_mb(deltas, 0.0, quantize=False)

        set_model_parameters(self.model, updated_params)

        elapsed = time.time() - self.start_time
        metrics = {
            "train_loss": total_loss / self.local_epochs,
            "payload_mb": self.payload_size_mb,
            "elapsed_seconds": elapsed,
            "tier": self.tier,
            "dp_enabled": self.dp_enabled,
        }

        return [p.detach().cpu().numpy() for p in updated_params], self.num_train_samples, metrics

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        set_model_parameters(self.model, [torch.from_numpy(p).to(self.device) for p in parameters])

        self.model.eval()
        correct = 0
        total = 0
        loss = 0.0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss += self.criterion(outputs, labels).item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        avg_loss = loss / len(self.val_loader)

        logger.info("Client %d - Val Accuracy: %.4f", self.client_id, accuracy)

        return avg_loss, len(self.val_loader.dataset), {"accuracy": accuracy, "tier": self.tier}


def main() -> None:
    import os
    import yaml

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if os.environ.get("PRIVACY_ENABLED", "").lower() == "true":
        config.setdefault("privacy", {})["enabled"] = True
        logger.info("Privacy enabled via environment variable")

    client_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    logging.basicConfig(level=getattr(logging, config["logging"]["level"]))
    
    fl.client.start_numpy_client(
        server_address="server:8080",
        client=AdaptiveFLClient(config, client_id)
    )


if __name__ == "__main__":
    main()