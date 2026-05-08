"""
Centralised configuration for the FL MEDIC-NET heterogeneous system.

Clients span 4 tiers:
  S — High-performance GPU server  (1 node)
  A — GPU workstation              (2 nodes)
  B — CPU workstation              (2 nodes)
  C — Edge INT8                    (2 nodes, client_6 drops at R28)
  D — Ultra-edge / IoT             (1 node, intermittent)

Servers:
  Server-0 (primary)   handles Tier S/A/B-left
  Server-1 (secondary) handles Tier B-right/C/D

Failover: if primary fails, secondary promotes itself to primary and
          broadcasts a failover event. Primary recovers after 3 rounds.
"""

from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Client configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClientConfig:
    id: str
    tier: str
    server_id: int           # which FL server this client reports to
    cpu_limit: float         # fractional CPU cores
    ram_limit_mb: int
    batch_size: int
    local_epochs: int
    model_variant: str       # "full" | "lightweight"
    compression: str         # "none" | "int8" | "int8+sparse"
    bandwidth_mbps: float    # simulated upload bandwidth
    dropout_prob: float      # probability of skipping a round (intermittent)
    freeze_stem: bool = False  # selectively freeze stem layers


ALL_CLIENTS: list[ClientConfig] = [
    # ── Tier S ── High-performance dedicated GPU server ──────────────────────
    ClientConfig(
        id="client_7", tier="S", server_id=0,
        cpu_limit=2.0, ram_limit_mb=4096, batch_size=32, local_epochs=5,
        model_variant="full", compression="none",
        bandwidth_mbps=1000.0, dropout_prob=0.0, freeze_stem=False,
    ),
    # ── Tier A ── GPU workstations ──────────────────────────────────────────
    ClientConfig(
        id="client_1", tier="A", server_id=0,
        cpu_limit=1.0, ram_limit_mb=1024, batch_size=16, local_epochs=3,
        model_variant="full", compression="none",
        bandwidth_mbps=100.0, dropout_prob=0.0, freeze_stem=False,
    ),
    ClientConfig(
        id="client_2", tier="A", server_id=0,
        cpu_limit=1.0, ram_limit_mb=1024, batch_size=16, local_epochs=3,
        model_variant="full", compression="none",
        bandwidth_mbps=100.0, dropout_prob=0.0, freeze_stem=False,
    ),
    # ── Tier B ── CPU workstations ───────────────────────────────────────────
    ClientConfig(
        id="client_3", tier="B", server_id=0,
        cpu_limit=0.75, ram_limit_mb=768, batch_size=8, local_epochs=2,
        model_variant="full", compression="none",
        bandwidth_mbps=50.0, dropout_prob=0.02, freeze_stem=True,
    ),
    ClientConfig(
        id="client_4", tier="B", server_id=1,
        cpu_limit=0.75, ram_limit_mb=768, batch_size=8, local_epochs=2,
        model_variant="full", compression="none",
        bandwidth_mbps=50.0, dropout_prob=0.02, freeze_stem=True,
    ),
    # ── Tier C ── Edge INT8 ──────────────────────────────────────────────────
    ClientConfig(
        id="client_5", tier="C", server_id=1,
        cpu_limit=0.5, ram_limit_mb=384, batch_size=4, local_epochs=1,
        model_variant="full", compression="int8",
        bandwidth_mbps=10.0, dropout_prob=0.05, freeze_stem=True,
    ),
    ClientConfig(
        id="client_6", tier="C", server_id=1,
        cpu_limit=0.5, ram_limit_mb=384, batch_size=4, local_epochs=1,
        model_variant="full", compression="int8",
        bandwidth_mbps=10.0, dropout_prob=0.05, freeze_stem=True,
    ),
    # ── Tier D ── Ultra-edge / IoT ───────────────────────────────────────────
    ClientConfig(
        id="client_8", tier="D", server_id=1,
        cpu_limit=0.25, ram_limit_mb=128, batch_size=2, local_epochs=1,
        model_variant="lightweight", compression="int8+sparse",
        bandwidth_mbps=1.5, dropout_prob=0.20, freeze_stem=True,
    ),
]

CLIENT_MAP: dict[str, ClientConfig] = {c.id: c for c in ALL_CLIENTS}

# ─────────────────────────────────────────────────────────────────────────────
# Server configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ServerConfig:
    id: int
    name: str
    role: str              # "primary" | "secondary"
    client_ids: list[str]
    failover_round: Optional[int] = None   # simulate failure at this round
    recovery_rounds: int = 3               # rounds until recovery

ALL_SERVERS: list[ServerConfig] = [
    ServerConfig(
        id=0, name="Server-0", role="primary",
        client_ids=["client_7", "client_1", "client_2", "client_3"],
        failover_round=None,
    ),
    ServerConfig(
        id=1, name="Server-1", role="secondary",
        client_ids=["client_4", "client_5", "client_6", "client_8"],
        failover_round=None,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# Training / DP-SGD hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────

C_CLIP   = 1.0    # gradient L2 norm clip
SIGMA    = 0.5    # Gaussian noise multiplier
MU       = 0.01   # FedProx proximal coefficient
DELTA    = 1e-5   # DP delta

TIER_LR  = {"S": 1e-2, "A": 5e-3, "B": 3e-3, "C": 1e-3, "D": 5e-4}

# ─────────────────────────────────────────────────────────────────────────────
# Communication / compression
# ─────────────────────────────────────────────────────────────────────────────

SPARSIFY_TOPK_RATIO = 0.10   # keep top 10 % of gradient values (Tier D)
