"""
FL MEDIC-NET — Python / PyTorch Federated Learning Service
FastAPI app that runs a real FedProx + DP-SGD simulation and streams
results over Server-Sent Events (SSE).

Routes (all under /fl):
  GET  /fl/status      — current simulation state
  POST /fl/simulate    — start a new training run
  POST /fl/reset       — clear results and reset state
  GET  /fl/stream      — SSE event stream (real-time round updates)
"""

import asyncio
import json
import logging
import os
import queue
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from fl_client import train_client, TIER_BATCH, TIER_EPOCHS, C_CLIP, SIGMA
from fl_data import generate_client_data, get_dataloader
from fl_model import fedavg, get_fresh_model
import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("fl_server")

# ─────────────────────────────────────────────
# Static model metadata (computed once at startup)
# ─────────────────────────────────────────────
_MODEL_META = {
    "model_params": get_fresh_model().count_parameters(),
    "architecture": "MedicalCNN (EfficientNet-B0 inspired, ~120K params)",
    "fl_strategy": "FedProx (μ=0.01) + Weighted FedAvg",
    "privacy": f"DP-SGD  C={C_CLIP}  σ={SIGMA}  δ=1e-5",
    "quantisation": "INT8 dynamic (Tier C only)",
    "dataset": "Synthetic Non-IID via Dirichlet(α=0.3), 32×32 grayscale",
}

# ─────────────────────────────────────────────
# Global simulation state
# ─────────────────────────────────────────────

CLIENT_CONFIG = [
    {"id": "client_1", "client_id": "client_1", "tier": "A",
     "cpu_limit": 1.0, "ram_limit_mb": 1024, "batch_size": 16, "local_epochs": 3, "compression_enabled": False},
    {"id": "client_2", "client_id": "client_2", "tier": "A",
     "cpu_limit": 1.0, "ram_limit_mb": 1024, "batch_size": 16, "local_epochs": 3, "compression_enabled": False},
    {"id": "client_3", "client_id": "client_3", "tier": "B",
     "cpu_limit": 0.75, "ram_limit_mb": 768, "batch_size": 8, "local_epochs": 2, "compression_enabled": False},
    {"id": "client_4", "client_id": "client_4", "tier": "B",
     "cpu_limit": 0.75, "ram_limit_mb": 768, "batch_size": 8, "local_epochs": 2, "compression_enabled": False},
    {"id": "client_5", "client_id": "client_5", "tier": "C",
     "cpu_limit": 0.5, "ram_limit_mb": 384, "batch_size": 4, "local_epochs": 1, "compression_enabled": True},
    {"id": "client_6", "client_id": "client_6", "tier": "C",
     "cpu_limit": 0.5, "ram_limit_mb": 384, "batch_size": 4, "local_epochs": 1, "compression_enabled": True},
]

sim_state = {
    "status": "idle",        # idle | running | complete | error
    "current_round": 0,
    "total_rounds": 30,
    "rounds": [],            # list of completed round summaries
    "client_statuses": {     # clientId → status string
        c["client_id"]: "idle" for c in CLIENT_CONFIG
    },
    "error": None,
    "started_at": None,
    "completed_at": None,
}

# Thread-safe broadcast queue — subscribers get a copy
_subscribers: list[queue.Queue] = []
_state_lock = threading.Lock()


def broadcast(event_type: str, data: dict) -> None:
    msg = json.dumps({"type": event_type, "data": data})
    dead = []
    for q in _subscribers:
        try:
            q.put_nowait(msg)
        except queue.Full:
            dead.append(q)
    for q in dead:
        _subscribers.remove(q)


# ─────────────────────────────────────────────
# Core FL simulation (runs in background thread)
# ─────────────────────────────────────────────

def run_simulation(total_rounds: int = 30) -> None:
    global sim_state
    logger.info("=== FL MEDIC-NET simulation starting ===")

    try:
        # Reset DB
        db.reset_simulation_data()

        # Seed client records
        client_records = [{**c, "status": "idle", "n_samples": 0, "last_round": None}
                          for c in CLIENT_CONFIG]
        db.upsert_clients(client_records)

        global_model = get_fresh_model()
        cumulative_epsilon = 0.0

        with _state_lock:
            sim_state["status"] = "running"
            sim_state["rounds"] = []
            sim_state["current_round"] = 0

        broadcast("simulation_started", {"total_rounds": total_rounds})

        for round_num in range(1, total_rounds + 1):
            round_start = datetime.now(timezone.utc)

            # client_6 simulates dropout after round 27 (FedProx resilience demo)
            active_clients = CLIENT_CONFIG if round_num <= 27 else CLIENT_CONFIG[:5]
            active_ids = [c["client_id"] for c in active_clients]

            with _state_lock:
                sim_state["current_round"] = round_num
                for c in CLIENT_CONFIG:
                    cid = c["client_id"]
                    if cid in active_ids:
                        sim_state["client_statuses"][cid] = "training"
                    else:
                        sim_state["client_statuses"][cid] = "disconnected"

            broadcast("round_started", {
                "round": round_num,
                "active_clients": active_ids,
                "client_statuses": dict(sim_state["client_statuses"]),
            })

            # ── Local training on each active client ──
            all_weights = []
            all_sample_counts = []
            round_client_metrics = []

            for c in active_clients:
                cid = c["client_id"]
                tier = c["tier"]
                batch_size = TIER_BATCH[tier]

                images, labels, pneumonia_frac, n_samples = generate_client_data(
                    int(cid.split("_")[1]), tier, round_seed=round_num
                )
                loader = get_dataloader(images, labels, batch_size)
                weights, metrics = train_client(
                    cid, tier, global_model, loader, n_samples, round_num
                )
                all_weights.append(weights)
                all_sample_counts.append(n_samples)
                round_client_metrics.append({
                    "round_number": round_num,
                    "client_id": cid,
                    "tier": tier,
                    **metrics,
                })

                broadcast("client_done", {
                    "round": round_num,
                    "client_id": cid,
                    "tier": tier,
                    "accuracy": metrics["accuracy"],
                    "loss": metrics["loss"],
                    "epsilon": metrics["epsilon_spent"],
                })

            # ── FedProx / weighted FedAvg aggregation ──
            global_weights = fedavg(
                global_model.get_weights(), all_weights, all_sample_counts
            )
            global_model.set_weights(global_weights)

            # Evaluate global model on held-out synthetic data
            global_model.eval()
            eval_images, eval_labels, _, _ = generate_client_data(
                0, "A", round_seed=round_num + 10000
            )
            with torch.no_grad():
                outputs = global_model(eval_images)
                preds = outputs.argmax(dim=1)
                global_accuracy = (preds == eval_labels).float().mean().item()
                global_loss = torch.nn.CrossEntropyLoss()(outputs, eval_labels).item()
            global_model.train()

            round_end = datetime.now(timezone.utc)
            duration_s = (round_end - round_start).total_seconds()
            round_epsilon = max(m["epsilon_spent"] for m in round_client_metrics)
            cumulative_epsilon += round_epsilon

            round_summary = {
                "round_number": round_num,
                "global_accuracy": round(global_accuracy, 4),
                "global_loss": round(global_loss, 4),
                "active_clients": len(active_clients),
                "total_clients": len(CLIENT_CONFIG),
                "status": "completed",
                "started_at": round_start.isoformat(),
                "completed_at": round_end.isoformat(),
                "duration_seconds": round(duration_s, 2),
                "epsilon_spent": round(round_epsilon, 5),
                "cumulative_epsilon": round(cumulative_epsilon, 4),
            }

            # Persist to DB
            db.insert_round(round_summary)
            db.insert_client_metrics(round_client_metrics)

            # Update client last_round
            for c in active_clients:
                c["last_round"] = round_num
                c["n_samples"] = next(
                    m["n_samples"] for m in round_client_metrics if m["client_id"] == c["client_id"]
                )
                c["status"] = "connected"
            if round_num > 27:
                CLIENT_CONFIG[5]["status"] = "disconnected"
            db.upsert_clients([{**c, "status": sim_state["client_statuses"].get(c["client_id"], "idle")}
                                for c in CLIENT_CONFIG])

            with _state_lock:
                sim_state["rounds"].append(round_summary)
                for c in active_clients:
                    sim_state["client_statuses"][c["client_id"]] = "connected"

            broadcast("round_complete", {
                "round": round_num,
                "global_accuracy": round_summary["global_accuracy"],
                "global_loss": round_summary["global_loss"],
                "epsilon_spent": round_summary["epsilon_spent"],
                "cumulative_epsilon": round_summary["cumulative_epsilon"],
                "duration_seconds": round_summary["duration_seconds"],
                "active_clients": len(active_clients),
                "client_statuses": dict(sim_state["client_statuses"]),
            })

            logger.info(
                f"Round {round_num}/{total_rounds} — "
                f"global acc={global_accuracy:.4f} loss={global_loss:.4f} "
                f"ε={cumulative_epsilon:.4f}"
            )

        with _state_lock:
            sim_state["status"] = "complete"
            sim_state["completed_at"] = datetime.now(timezone.utc).isoformat()

        broadcast("simulation_complete", {
            "total_rounds": total_rounds,
            "final_accuracy": sim_state["rounds"][-1]["global_accuracy"] if sim_state["rounds"] else 0,
            "cumulative_epsilon": cumulative_epsilon,
        })
        logger.info("=== Simulation complete ===")

    except Exception as exc:
        logger.exception("Simulation failed")
        with _state_lock:
            sim_state["status"] = "error"
            sim_state["error"] = str(exc)
        broadcast("simulation_error", {"error": str(exc)})


# ─────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FL MEDIC-NET API ready")
    yield
    logger.info("FL MEDIC-NET API shutting down")


app = FastAPI(title="FL MEDIC-NET Python Service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/fl/healthz")
async def health():
    return {"status": "ok", "runtime": "python", "torch_version": torch.__version__}


@app.get("/fl/status")
async def status():
    with _state_lock:
        return JSONResponse(content={**sim_state, **_MODEL_META})


@app.post("/fl/simulate")
async def start_simulation():
    with _state_lock:
        if sim_state["status"] == "running":
            return JSONResponse({"error": "Simulation already running"}, status_code=409)
        sim_state.update({
            "status": "idle",
            "current_round": 0,
            "rounds": [],
            "error": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "client_statuses": {c["client_id"]: "idle" for c in CLIENT_CONFIG},
        })

    thread = threading.Thread(target=run_simulation, args=(30,), daemon=True)
    thread.start()
    return {"started": True, "message": "FL simulation launched on background thread"}


@app.post("/fl/reset")
async def reset():
    with _state_lock:
        if sim_state["status"] == "running":
            return JSONResponse({"error": "Cannot reset while running"}, status_code=409)
        sim_state.update({
            "status": "idle",
            "current_round": 0,
            "rounds": [],
            "error": None,
            "started_at": None,
            "completed_at": None,
            "client_statuses": {c["client_id"]: "idle" for c in CLIENT_CONFIG},
        })
    return {"reset": True}


async def event_generator() -> AsyncGenerator[str, None]:
    """SSE generator — each subscriber gets its own queue."""
    q: queue.Queue = queue.Queue(maxsize=256)
    _subscribers.append(q)
    try:
        # Send current state immediately on connect (includes static model metadata)
        with _state_lock:
            snapshot = {**sim_state, **_MODEL_META}
        yield f"data: {json.dumps({'type': 'snapshot', 'data': snapshot})}\n\n"

        while True:
            try:
                msg = q.get(timeout=15)
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield ": heartbeat\n\n"
    finally:
        if q in _subscribers:
            _subscribers.remove(q)


@app.get("/fl/stream")
async def stream():
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("FL_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
