"""
Database helpers — write FL training metrics to PostgreSQL.
Reuses the same schema created by the Drizzle migration (rounds, clients,
client_metrics tables).
"""

import os
import logging
from typing import Dict, Any

import psycopg2
from psycopg2.extras import execute_values

logger = logging.getLogger(__name__)

_conn = None


def get_conn():
    global _conn
    if _conn is None or _conn.closed:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL environment variable not set")
        _conn = psycopg2.connect(url)
        _conn.autocommit = False
    return _conn


def reset_simulation_data() -> None:
    """Clear previous simulation data so a fresh run can be stored."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM client_metrics")
    cur.execute("DELETE FROM rounds")
    cur.execute("DELETE FROM clients")
    conn.commit()
    cur.close()


def upsert_clients(clients: list) -> None:
    """Insert/update the 6 hospital client records."""
    conn = get_conn()
    cur = conn.cursor()
    for c in clients:
        cur.execute("""
            INSERT INTO clients
              (id, client_id, tier, status, n_samples, cpu_limit,
               ram_limit_mb, batch_size, local_epochs, compression_enabled, last_round)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (id) DO UPDATE SET
              status = EXCLUDED.status,
              last_round = EXCLUDED.last_round
        """, (
            c["id"], c["client_id"], c["tier"], c["status"],
            c["n_samples"], c["cpu_limit"], c["ram_limit_mb"],
            c["batch_size"], c["local_epochs"], c["compression_enabled"],
            c.get("last_round"),
        ))
    conn.commit()
    cur.close()


def insert_round(round_data: Dict[str, Any]) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO rounds
          (round_number, global_accuracy, global_loss, active_clients,
           total_clients, status, started_at, completed_at,
           duration_seconds, epsilon_spent)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (round_number) DO UPDATE SET
          global_accuracy = EXCLUDED.global_accuracy,
          global_loss     = EXCLUDED.global_loss,
          active_clients  = EXCLUDED.active_clients,
          status          = EXCLUDED.status,
          completed_at    = EXCLUDED.completed_at,
          duration_seconds= EXCLUDED.duration_seconds,
          epsilon_spent   = EXCLUDED.epsilon_spent
    """, (
        round_data["round_number"],
        round_data["global_accuracy"],
        round_data["global_loss"],
        round_data["active_clients"],
        round_data["total_clients"],
        round_data["status"],
        round_data["started_at"],
        round_data["completed_at"],
        round_data["duration_seconds"],
        round_data["epsilon_spent"],
    ))
    conn.commit()
    cur.close()


def insert_client_metrics(metrics: list) -> None:
    conn = get_conn()
    cur = conn.cursor()
    execute_values(cur, """
        INSERT INTO client_metrics
          (round_number, client_id, tier, loss, accuracy,
           n_samples, duration_seconds, epsilon_spent)
        VALUES %s
    """, [
        (m["round_number"], m["client_id"], m["tier"],
         m["loss"], m["accuracy"], m["n_samples"],
         m["duration_seconds"], m["epsilon_spent"])
        for m in metrics
    ])
    conn.commit()
    cur.close()
