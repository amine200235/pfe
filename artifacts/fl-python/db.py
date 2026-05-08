"""
Database helpers — write FL training metrics to PostgreSQL.
Uses the schema created by Drizzle (rounds, clients, client_metrics).
"""

import os
import logging
from typing import Any, Dict

import psycopg2
from psycopg2.extras import execute_values

logger = logging.getLogger(__name__)
_conn = None


def get_conn():
    global _conn
    if _conn is None or _conn.closed:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL not set")
        _conn = psycopg2.connect(url)
        _conn.autocommit = False
        _ensure_columns(_conn)
    return _conn


def _ensure_columns(conn) -> None:
    """Idempotent migration: add new columns if they don't exist yet."""
    cur = conn.cursor()
    try:
        for stmt in [
            "ALTER TABLE rounds ADD COLUMN IF NOT EXISTS bytes_total BIGINT NOT NULL DEFAULT 0",
            "ALTER TABLE rounds ADD COLUMN IF NOT EXISTS precision REAL NOT NULL DEFAULT 0",
            "ALTER TABLE rounds ADD COLUMN IF NOT EXISTS recall    REAL NOT NULL DEFAULT 0",
            "ALTER TABLE rounds ADD COLUMN IF NOT EXISTS f1        REAL NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS bytes_up BIGINT NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS capability_score REAL NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS width_mult       REAL NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS pruning_ratio   REAL NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS batch_size      INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE client_metrics ADD COLUMN IF NOT EXISTS epochs          INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS server_id      INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS model_variant  TEXT NOT NULL DEFAULT 'full'",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS compression    TEXT NOT NULL DEFAULT 'none'",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS bandwidth_mbps REAL NOT NULL DEFAULT 100",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS dropout_prob   REAL NOT NULL DEFAULT 0",
            "ALTER TABLE clients ADD COLUMN IF NOT EXISTS freeze_stem    BOOLEAN NOT NULL DEFAULT FALSE",
        ]:
            cur.execute(stmt)
        conn.commit()
    except Exception as exc:
        conn.rollback()
        logger.warning("Schema migration skipped: %s", exc)
    finally:
        cur.close()


def reset_simulation_data() -> None:
    conn = get_conn()
    cur  = conn.cursor()
    cur.execute("DELETE FROM client_metrics")
    cur.execute("DELETE FROM rounds")
    # NOTE: Do NOT delete from clients — they are managed via CRUD
    conn.commit()
    cur.close()


def upsert_clients(clients: list) -> None:
    conn = get_conn()
    cur  = conn.cursor()
    for c in clients:
        cur.execute("""
            INSERT INTO clients
              (id, client_id, tier, status, n_samples, cpu_limit,
               ram_limit_mb, batch_size, local_epochs, compression, 
               server_id, model_variant, bandwidth_mbps, dropout_prob, 
               freeze_stem, last_round)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (id) DO UPDATE SET
              status       = EXCLUDED.status,
              n_samples    = EXCLUDED.n_samples,
              last_round   = EXCLUDED.last_round,
              tier         = EXCLUDED.tier,
              batch_size   = EXCLUDED.batch_size,
              local_epochs = EXCLUDED.local_epochs,
              compression  = EXCLUDED.compression,
              server_id    = EXCLUDED.server_id,
              model_variant= EXCLUDED.model_variant,
              bandwidth_mbps=EXCLUDED.bandwidth_mbps,
              dropout_prob = EXCLUDED.dropout_prob,
              freeze_stem  = EXCLUDED.freeze_stem
        """, (
            c["id"], c["client_id"], c["tier"], c["status"],
            c["n_samples"], c["cpu_limit"], c["ram_limit_mb"],
            c["batch_size"], c["local_epochs"], c["compression"],
            c["server_id"], c["model_variant"], c["bandwidth_mbps"],
            c["dropout_prob"], c["freeze_stem"], c.get("last_round"),
        ))
    conn.commit()
    cur.close()


def get_clients() -> list:
    conn = get_conn()
    cur  = conn.cursor()
    cur.execute("SELECT * FROM clients ORDER BY client_id")
    cols = [desc[0] for desc in cur.description]
    rows = cur.fetchall()
    cur.close()
    return [dict(zip(cols, row)) for row in rows]


def insert_round(round_data: Dict[str, Any]) -> None:
    conn = get_conn()
    cur  = conn.cursor()
    cur.execute("""
        INSERT INTO rounds
          (round_number, global_accuracy, global_loss, active_clients,
           total_clients, status, started_at, completed_at,
           duration_seconds, epsilon_spent, bytes_total,
           precision, recall, f1)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (round_number) DO UPDATE SET
          global_accuracy  = EXCLUDED.global_accuracy,
          global_loss      = EXCLUDED.global_loss,
          active_clients   = EXCLUDED.active_clients,
          status           = EXCLUDED.status,
          completed_at     = EXCLUDED.completed_at,
          duration_seconds = EXCLUDED.duration_seconds,
          epsilon_spent    = EXCLUDED.epsilon_spent,
          bytes_total      = EXCLUDED.bytes_total,
          precision        = EXCLUDED.precision,
          recall           = EXCLUDED.recall,
          f1               = EXCLUDED.f1
    """, (
        round_data["round_number"], round_data["global_accuracy"],
        round_data["global_loss"],  round_data["active_clients"],
        round_data["total_clients"], round_data["status"],
        round_data["started_at"],   round_data["completed_at"],
        round_data["duration_seconds"], round_data["epsilon_spent"],
        round_data.get("bytes_total", 0),
        round_data.get("precision", 0.0),
        round_data.get("recall", 0.0),
        round_data.get("f1", 0.0),
    ))
    conn.commit()
    cur.close()


def insert_client_metrics(metrics: list) -> None:
    conn = get_conn()
    cur  = conn.cursor()
    execute_values(cur, """
        INSERT INTO client_metrics
          (round_number, client_id, tier, loss, accuracy,
           n_samples, duration_seconds, epsilon_spent, bytes_up,
           capability_score, width_mult, pruning_ratio, batch_size, epochs)
        VALUES %s
    """, [
        (m["round_number"], m["client_id"], m["tier"],
         m["loss"], m["accuracy"], m["n_samples"],
         m["duration_seconds"], m["epsilon_spent"],
         m.get("bytes_up", 0),
         m.get("capability_score", 0.0),
         m.get("width_mult", 0.0),
         m.get("pruning_ratio", 0.0),
         m.get("batch_size", 0),
         m.get("epochs", 0))
        for m in metrics
    ])
    conn.commit()
    cur.close()
