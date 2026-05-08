"""
Dual federated server implementation for FL MEDIC-NET.

Architecture:
  Server-0 (primary)   — coordinates Tier S/A/B clients
  Server-1 (secondary) — coordinates Tier B/C/D clients
  HierarchicalAggregator — merges the two servers' models into a global model

Features:
  - Per-server weighted FedAvg aggregation
  - Hierarchical (two-level) aggregation
  - Health monitoring with simulated failover at configurable round
  - Peer synchronisation between servers
  - Load balancing metrics
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from config import ServerConfig, ALL_SERVERS
from fl_model import MedicalCNN, fedavg, get_fresh_model

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Server health states
# ─────────────────────────────────────────────────────────────────────────────

class ServerStatus:
    ONLINE   = "online"
    DEGRADED = "degraded"   # high latency / partial loss
    FAILED   = "failed"     # full outage — failover triggered
    RECOVERY = "recovery"   # coming back up


@dataclass
class ServerMetrics:
    round_number: int = 0
    clients_served: int = 0
    aggregation_ms: float = 0.0
    bytes_received: int = 0
    bytes_sent: int = 0
    failover_count: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# FLServer
# ─────────────────────────────────────────────────────────────────────────────

class FLServer:
    """
    Represents one federated learning coordination server.
    Maintains a local model, aggregates updates from its clients,
    and can sync with a peer server.
    """

    def __init__(self, config: ServerConfig, global_model: MedicalCNN):
        self.config = config
        self.id = config.id
        self.name = config.name
        self.role = config.role   # may change on failover
        self.status = ServerStatus.ONLINE
        self.model = global_model
        self.metrics = ServerMetrics()
        self._failure_start_round: Optional[int] = None

    # ── Aggregation ──────────────────────────────────────────────────────────

    def aggregate(
        self,
        client_weights: List[List[torch.Tensor]],
        sample_counts: List[int],
        capability_scores: List[float],
        round_num: int,
    ) -> List[torch.Tensor]:
        """
        Weighted FedAvg biased by client capability score.

        capability_score ∈ [0, 1]: higher → more weight in aggregation.
        The effective sample count is scaled by capability_score so
        high-performance clients influence the global model more.
        """
        t0 = time.time()
        if not client_weights:
            return self.model.get_weights()

        # Combine sample count with capability bias
        effective_counts = [
            n * score for n, score in zip(sample_counts, capability_scores)
        ]
        aggregated = fedavg(self.model.get_weights(), client_weights, effective_counts)
        self.model.set_weights(aggregated)

        self.metrics.aggregation_ms = (time.time() - t0) * 1000
        self.metrics.clients_served = len(client_weights)
        self.metrics.round_number = round_num
        logger.info(
            f"[{self.name}] R{round_num} aggregated {len(client_weights)} clients "
            f"in {self.metrics.aggregation_ms:.1f}ms"
        )
        return aggregated

    # ── Health / Failover ────────────────────────────────────────────────────

    def check_health(self, round_num: int) -> str:
        """Simulate health transitions based on configured failover round."""
        cfg = self.config
        if cfg.failover_round and round_num == cfg.failover_round:
            self.status = ServerStatus.FAILED
            self._failure_start_round = round_num
            logger.warning(f"[{self.name}] FAILED at round {round_num} — triggering failover")

        elif self.status == ServerStatus.FAILED:
            rounds_down = round_num - (self._failure_start_round or round_num)
            if rounds_down >= cfg.recovery_rounds:
                self.status = ServerStatus.RECOVERY
                logger.info(f"[{self.name}] Recovering (round {round_num})")

        elif self.status == ServerStatus.RECOVERY:
            self.status = ServerStatus.ONLINE
            self.metrics.failover_count += 1
            logger.info(f"[{self.name}] Back ONLINE (round {round_num})")

        return self.status

    @property
    def is_available(self) -> bool:
        return self.status in (ServerStatus.ONLINE, ServerStatus.DEGRADED)

    # ── Peer synchronisation ─────────────────────────────────────────────────

    def sync_from_peer(self, peer: "FLServer", alpha: float = 0.5) -> None:
        """
        Mix this server's model with a peer's model.
        Used after hierarchical aggregation to keep both servers aligned.
        """
        own = self.model.get_weights()
        peer_w = peer.model.get_weights()
        merged = [alpha * o + (1 - alpha) * p for o, p in zip(own, peer_w)]
        self.model.set_weights(merged)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "status": self.status,
            "clients": self.config.client_ids,
            "round": self.metrics.round_number,
            "clients_served": self.metrics.clients_served,
            "aggregation_ms": round(self.metrics.aggregation_ms, 2),
            "failover_count": self.metrics.failover_count,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Hierarchical Aggregator
# ─────────────────────────────────────────────────────────────────────────────

class HierarchicalAggregator:
    """
    Two-level FL aggregation:
      1. Each FLServer aggregates its own client updates.
      2. This class merges the two servers into one global model.

    If one server is down, the other server's model is used directly
    (degraded-mode aggregation).
    """

    def __init__(self):
        global_model = get_fresh_model()
        self.servers: List[FLServer] = [
            FLServer(cfg, get_fresh_model()) for cfg in ALL_SERVERS
        ]
        self.global_model = global_model
        self._roles_swapped = False

    def get_server(self, server_id: int) -> FLServer:
        return next(s for s in self.servers if s.id == server_id)

    def get_primary(self) -> FLServer:
        return next(s for s in self.servers if s.role == "primary")

    def get_secondary(self) -> FLServer:
        return next(s for s in self.servers if s.role == "secondary")

    def server_weights(self) -> List[List[torch.Tensor]]:
        return [s.model.get_weights() for s in self.servers if s.is_available]

    def global_aggregate(self, round_num: int) -> List[torch.Tensor]:
        """
        Merge available server models → global model.
        Falls back gracefully when only one server is online.
        """
        available = [s for s in self.servers if s.is_available]
        if not available:
            logger.error("No servers available — keeping previous global model")
            return self.global_model.get_weights()

        # Equal weighting between servers; could be biased by clients_served
        counts = [max(s.metrics.clients_served, 1) for s in available]
        all_weights = [s.model.get_weights() for s in available]
        global_w = fedavg(self.global_model.get_weights(), all_weights, counts)
        self.global_model.set_weights(global_w)

        # Sync both server models to the global
        for s in self.servers:
            s.model.set_weights(global_w)

        return global_w

    def maybe_failover(self, round_num: int) -> Optional[str]:
        """
        Check health of all servers; trigger role swap if primary fails.
        Returns event description or None.
        """
        event = None
        for s in self.servers:
            prev = s.status
            new = s.check_health(round_num)
            if prev != new:
                if new == ServerStatus.FAILED and s.role == "primary" and not self._roles_swapped:
                    # Promote secondary → primary
                    for srv in self.servers:
                        srv.role = "secondary" if srv.role == "primary" else "primary"
                    self._roles_swapped = True
                    event = f"FAILOVER: {s.name} went down — {self.get_primary().name} promoted to primary"
                    logger.warning(event)
                elif new == ServerStatus.ONLINE and self._roles_swapped:
                    # Re-promote original primary when recovered
                    for srv in self.servers:
                        srv.role = "secondary" if srv.role == "primary" else "primary"
                    self._roles_swapped = False
                    event = f"RECOVERY: {s.name} back online — roles restored"
                    logger.info(event)
        return event

    def servers_to_dict(self) -> list:
        return [s.to_dict() for s in self.servers]
