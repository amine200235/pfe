"""
Centralised configuration for the FL MEDIC-NET heterogeneous system.

Clients span 5 tiers (S, A, B, C, D) with varying hardware and privacy constraints.
Configuration is now dynamically loaded from the database to support CRUD operations.
"""

import logging
from dataclasses import dataclass, asdict
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Client configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClientConfig:
    id: str                  # Unique ID (e.g., client_1)
    client_id: str           # Human-readable name (e.g., Hospital 1)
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
    status: str = "idle"
    n_samples: int = 0


DEFAULT_CLIENTS: list[ClientConfig] = [
    # ── Initial 2 Clients ──
    ClientConfig(
        id="client_7", client_id="Hospital 7 (High-Perf)", tier="S", server_id=0,
        cpu_limit=2.0, ram_limit_mb=4096, batch_size=32, local_epochs=5,
        model_variant="full", compression="none",
        bandwidth_mbps=1000.0, dropout_prob=0.0, freeze_stem=False,
    ),
    ClientConfig(
        id="client_1", client_id="Hospital 1 (Workstation)", tier="A", server_id=0,
        cpu_limit=1.0, ram_limit_mb=1024, batch_size=16, local_epochs=3,
        model_variant="full", compression="none",
        bandwidth_mbps=100.0, dropout_prob=0.0, freeze_stem=False,
    ),
]

# This will be populated dynamically from DB
ALL_CLIENTS: list[ClientConfig] = []
CLIENT_MAP: dict[str, ClientConfig] = {}

def sync_clients_from_db():
    """Fetch active clients from DB and update ALL_CLIENTS / CLIENT_MAP."""
    global ALL_CLIENTS, CLIENT_MAP
    import db
    
    try:
        db_rows = db.get_clients()
        if not db_rows:
            # Initial seed
            logger.info("Database empty, seeding with 2 default clients")
            seed_data = [asdict(c) for c in DEFAULT_CLIENTS]
            db.upsert_clients(seed_data)
            db_rows = db.get_clients()
        
        new_clients = []
        for r in db_rows:
            new_clients.append(ClientConfig(
                id=r["id"],
                client_id=r["client_id"],
                tier=r["tier"],
                server_id=r["server_id"],
                cpu_limit=r["cpu_limit"],
                ram_limit_mb=r["ram_limit_mb"],
                batch_size=r["batch_size"],
                local_epochs=r["local_epochs"],
                model_variant=r["model_variant"],
                compression=r["compression"],
                bandwidth_mbps=r["bandwidth_mbps"],
                dropout_prob=r["dropout_prob"],
                freeze_stem=r["freeze_stem"],
                status=r["status"],
                n_samples=r.get("n_samples", 0)
            ))
        
        ALL_CLIENTS = new_clients
        CLIENT_MAP = {c.id: c for c in ALL_CLIENTS}
        logger.info(f"Synchronised {len(ALL_CLIENTS)} clients from database")
    except Exception as e:
        logger.error(f"Failed to sync clients from DB: {e}")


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
        client_ids=["client_7", "client_1"],
        failover_round=None,
    ),
    ServerConfig(
        id=1, name="Server-1", role="secondary",
        client_ids=[],
        failover_round=None,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# Training / DP-SGD hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────

C_CLIP   = 1.0    # gradient L2 norm clip
SIGMA    = 0.05   # Gaussian noise multiplier
MU       = 0.05   # FedProx proximal coefficient
DELTA    = 1e-5   # DP delta

TIER_LR  = {"S": 2e-2, "A": 1.5e-2, "B": 1e-2, "C": 8e-3, "D": 5e-3}

# ─────────────────────────────────────────────────────────────────────────────
# Communication / compression
# ─────────────────────────────────────────────────────────────────────────────

SPARSIFY_TOPK_RATIO = 0.10   # keep top 10 % of gradient values (Tier D)
