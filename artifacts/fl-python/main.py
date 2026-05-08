"""
FL MEDIC-NET — Python / PyTorch Federated Learning Service
FastAPI app orchestrating a heterogeneous dual-server FL simulation.

Routes (all under /fl):
  GET  /fl/healthz    — liveness probe
  GET  /fl/status     — full simulation state + model/server metadata
  POST /fl/simulate   — start a new 30-round training run
  POST /fl/reset      — clear state
  GET  /fl/stream     — SSE event stream (real-time round/client/server updates)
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
from fastapi import FastAPI, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from config import ALL_CLIENTS, CLIENT_MAP, ALL_SERVERS, C_CLIP, SIGMA, MU, DELTA, TIER_LR, SPARSIFY_TOPK_RATIO
from fl_client import train_client, capability_score
from fl_data import generate_client_data, get_dataloader, using_real_data, generate_test_batch
from fl_model import get_fresh_model, fedavg
from fl_server import HierarchicalAggregator
from inference import preprocess_image, predict, grad_cam_b64
import db

# Module-level global model for inference (updated after each FL round)
_global_model   = get_fresh_model()
_baseline_model = get_fresh_model()   # stays permanently untrained (random weights)
_model_trained  = False
_infer_lock     = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("fl_server_main")

# Limit PyTorch intra-op threads globally so training never starves uvicorn workers
torch.set_num_threads(1)

# ─────────────────────────────────────────────────────────────────────────────
# Static model metadata (computed once at startup)
# ─────────────────────────────────────────────────────────────────────────────

_FULL_MODEL_PARAMS = get_fresh_model().count_parameters()

_REAL_DATA = using_real_data()
_MODEL_META = {
    "model_params": _FULL_MODEL_PARAMS,
    "architecture": f"MedicalCNN (EfficientNet-B0 style, {_FULL_MODEL_PARAMS:,} params) + LightweightCNN (Tier D, ~3.2K params)",
    "fl_strategy": "Hierarchical FedProx (μ=0.01) + Weighted FedAvg (capability-biased)",
    "privacy": f"DP-SGD  C={C_CLIP}  σ={SIGMA}  δ=1e-5  (Tier S exempt)",
    "quantisation": "INT8 dynamic (Tier C/D) + Top-10% sparsification (Tier D)",
    "dataset": (
        "Chest X-ray Pneumonia (Kaggle) — 5,216 real JPEG images, "
        "Non-IID Dirichlet(α=0.3) per-client split, 32×32 grayscale"
        if _REAL_DATA else
        "Synthetic Non-IID via Dirichlet(α=0.3), 32×32 grayscale (archive not mounted)"
    ),
    "servers": 2,
    "total_clients": 0,  # dynamic
    "tiers": "S / A / B / C / D",
}

# ─────────────────────────────────────────────────────────────────────────────
# Global simulation state
# ─────────────────────────────────────────────────────────────────────────────

def _init_state() -> dict:
    return {
        "status": "idle",
        "current_round": 0,
        "total_rounds": 30,
        "rounds": [],
        "client_statuses": {c.id: "idle" for c in ALL_CLIENTS},
        "client_bytes": {c.id: 0 for c in ALL_CLIENTS},
        "client_accuracies": {c.id: None for c in ALL_CLIENTS},
        "servers": [
            {"id": s.id, "name": s.name, "role": s.role,
             "status": "online", "clients": s.client_ids,
             "aggregation_ms": 0, "failover_count": 0}
            for s in ALL_SERVERS
        ],
        "server_event": None,
        "error": None,
        "started_at": None,
        "completed_at": None,
    }

sim_state = _init_state()
_state_lock = threading.Lock()
_subscribers: list[queue.Queue] = []


def broadcast(event_type: str, data: dict) -> None:
    msg = json.dumps({"type": event_type, "data": data})
    dead = []
    for q in _subscribers:
        try:
            q.put_nowait(msg)
        except queue.Full:
            dead.append(q)
    for q in dead:
        try:
            _subscribers.remove(q)
        except ValueError:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(total_rounds: int = 30) -> None:
    global sim_state
    logger.info("=== FL MEDIC-NET heterogeneous simulation starting ===")

    try:
        from config import sync_clients_from_db
        sync_clients_from_db()
        from config import ALL_CLIENTS, CLIENT_MAP, ALL_SERVERS

        db.reset_simulation_data()

        aggregator = HierarchicalAggregator()
        cumulative_epsilon = 0.0

        with _state_lock:
            sim_state["status"] = "running"
            sim_state["rounds"] = []
            sim_state["current_round"] = 0
            # Refresh client list in state
            sim_state["client_statuses"] = {c.id: "idle" for c in ALL_CLIENTS}

        _MODEL_META["total_clients"] = len(ALL_CLIENTS)

        broadcast("simulation_started", {
            "total_rounds": total_rounds,
            "clients": len(ALL_CLIENTS),
            "servers": len(ALL_SERVERS),
        })

        # Update sim_state["servers"] with dynamic client counts
        with _state_lock:
            sim_state["servers"] = []
            for s in ALL_SERVERS:
                server_clients = [c.id for c in ALL_CLIENTS if c.server_id == s.id]
                sim_state["servers"].append({
                    "id": s.id, "name": s.name, "role": s.role,
                    "status": "online", "clients": server_clients,
                    "aggregation_ms": 0, "failover_count": 0
                })

        for round_num in range(1, total_rounds + 1):
            round_start = datetime.now(timezone.utc)

            # ── Server health check / failover ────────────────────────────────
            failover_event = aggregator.maybe_failover(round_num)

            # ── Determine active clients ─────────────────────────────────────
            active_clients = ALL_CLIENTS
            active_ids = [c.id for c in active_clients]

            with _state_lock:
                sim_state["current_round"] = round_num
                sim_state["server_event"] = failover_event
                sim_state["servers"] = aggregator.servers_to_dict()
                for c in ALL_CLIENTS:
                    sim_state["client_statuses"][c.id] = "training"

            broadcast("round_started", {
                "round": round_num,
                "active_clients": active_ids,
                "client_statuses": dict(sim_state["client_statuses"]),
                "servers": aggregator.servers_to_dict(),
                "server_event": failover_event,
            })

            # ── Local training (per-server groups) ───────────────────────────
            server_client_weights: dict[int, list] = {0: [], 1: []}
            server_sample_counts:  dict[int, list] = {0: [], 1: []}
            server_cap_scores:     dict[int, list] = {0: [], 1: []}
            round_client_metrics = []
            total_bytes = 0

            for cfg in active_clients:
                srv = aggregator.get_server(cfg.server_id)
                global_model = srv.model if srv.is_available else aggregator.global_model

                # Adaptive parameters are now computed inside train_client
                weights, metrics = train_client(
                    cfg, global_model, None, 0, round_num
                )

                cstatus = "dropout" if metrics["dropout"] else "connected"

                if weights is not None:
                    sid = cfg.server_id if aggregator.get_server(cfg.server_id).is_available else \
                          (1 if cfg.server_id == 0 else 0)
                    server_client_weights[sid].append(weights)
                    server_sample_counts[sid].append(
                        metrics["n_samples"] * metrics["capability_score"]
                    )
                    server_cap_scores[sid].append(metrics["capability_score"])
                    total_bytes += metrics["bytes_up"]

                round_client_metrics.append({
                    "round_number": round_num,
                    "client_id": cfg.id,
                    "tier": cfg.tier,
                    "loss": metrics["loss"] if not metrics["dropout"] else 0.0,
                    "accuracy": metrics["accuracy"] if not metrics["dropout"] else 0.0,
                    "n_samples": metrics["n_samples"],
                    "duration_seconds": metrics["duration_s"],
                    "epsilon_spent": metrics["epsilon_spent"],
                    "bytes_up": metrics.get("bytes_up", 0),
                    "capability_score": metrics.get("capability_score", 0.0),
                    "width_mult":       metrics.get("width_mult", 1.0),
                    "pruning_ratio":    metrics.get("pruning_ratio", 0.0),
                    "batch_size":       metrics.get("batch_size", 32),
                    "epochs":           metrics.get("epochs", 5),
                })

                with _state_lock:
                    sim_state["client_statuses"][cfg.id] = cstatus
                    if metrics["bytes_up"]:
                        sim_state["client_bytes"][cfg.id] = \
                            sim_state["client_bytes"].get(cfg.id, 0) + metrics["bytes_up"]
                    if metrics.get("accuracy") is not None:
                        sim_state["client_accuracies"][cfg.id] = round(metrics["accuracy"], 4)

                broadcast("client_done", {
                    "round": round_num,
                    "client_id": cfg.id,
                    "tier": cfg.tier,
                    "server_id": cfg.server_id,
                    "accuracy": metrics["accuracy"],
                    "loss": metrics["loss"],
                    "epsilon": metrics["epsilon_spent"],
                    "bytes_up": metrics["bytes_up"],
                    "sparsity": metrics.get("sparsity_ratio"),
                    "dropout": metrics["dropout"],
                    "capability": metrics.get("capability_score"),
                    "width_mult": metrics.get("width_mult"),
                    "pruning":    metrics.get("pruning_ratio"),
                })

            # ── Per-server aggregation ────────────────────────────────────────
            for srv in aggregator.servers:
                if srv.is_available and server_client_weights[srv.id]:
                    srv.aggregate(
                        server_client_weights[srv.id],
                        server_sample_counts[srv.id],
                        server_cap_scores[srv.id],
                        round_num,
                    )

            # ── Global hierarchical aggregation ───────────────────────────────
            aggregator.global_aggregate(round_num)

            # ── Expose trained model for inference endpoint ───────────────────
            global _global_model, _model_trained
            with _infer_lock:
                _global_model = aggregator.global_model
                _model_trained = True

            # ── Global evaluation on real held-out test images ────────────────
            aggregator.global_model.eval()
            eval_images, eval_labels = generate_test_batch(n=200, seed=round_num)
            with torch.no_grad():
                out   = aggregator.global_model(eval_images)
                preds = out.argmax(dim=1)
                global_accuracy = (preds == eval_labels).float().mean().item()
                global_loss     = torch.nn.CrossEntropyLoss()(out, eval_labels).item()

            # Real confusion-matrix metrics (PNEUMONIA = positive class = 1)
            tp = int(((preds == 1) & (eval_labels == 1)).sum().item())
            fp = int(((preds == 1) & (eval_labels == 0)).sum().item())
            fn = int(((preds == 0) & (eval_labels == 1)).sum().item())
            global_precision = tp / max(tp + fp, 1)
            global_recall    = tp / max(tp + fn, 1)
            global_f1 = (
                2 * global_precision * global_recall
                / max(global_precision + global_recall, 1e-8)
            )
            aggregator.global_model.train()

            round_end    = datetime.now(timezone.utc)
            duration_s   = (round_end - round_start).total_seconds()
            round_eps    = max((m["epsilon_spent"] for m in round_client_metrics), default=0.0)
            cumulative_epsilon += round_eps
            n_active     = sum(1 for m in round_client_metrics if not round_client_metrics[0].get("dropout", False))

            round_summary = {
                "round_number": round_num,
                "global_accuracy": round(global_accuracy, 4),
                "global_loss":     round(global_loss, 4),
                "precision":       round(global_precision, 4),
                "recall":          round(global_recall, 4),
                "f1":              round(global_f1, 4),
                "active_clients":  len([c for c in active_clients]),
                "total_clients":   len(ALL_CLIENTS),
                "status": "completed",
                "started_at":       round_start.isoformat(),
                "completed_at":     round_end.isoformat(),
                "duration_seconds": round(duration_s, 2),
                "epsilon_spent":    round(round_eps, 5),
                "cumulative_epsilon": round(cumulative_epsilon, 4),
                "bytes_total":      total_bytes,
            }

            db.insert_round(round_summary)
            db.insert_client_metrics(round_client_metrics)

            # Update client DB records
            updated_records = []
            for c in ALL_CLIENTS:
                m_list = [m for m in round_client_metrics if m["client_id"] == c.id]
                updated_records.append({
                    "id": c.id, "client_id": c.client_id, "tier": c.tier,
                    "status": sim_state["client_statuses"].get(c.id, "idle"),
                    "n_samples": m_list[0]["n_samples"] if m_list else 0,
                    "cpu_limit": c.cpu_limit, "ram_limit_mb": c.ram_limit_mb,
                    "batch_size": c.batch_size, "local_epochs": c.local_epochs,
                    "compression": c.compression,
                    "server_id": c.server_id,
                    "model_variant": c.model_variant,
                    "bandwidth_mbps": c.bandwidth_mbps,
                    "dropout_prob": c.dropout_prob,
                    "freeze_stem": c.freeze_stem,
                    "last_round": round_num,
                })
            db.upsert_clients(updated_records)

            with _state_lock:
                sim_state["rounds"].append(round_summary)
                sim_state["servers"] = aggregator.servers_to_dict()

            broadcast("round_complete", {
                "round": round_num,
                "global_accuracy":    round_summary["global_accuracy"],
                "global_loss":        round_summary["global_loss"],
                "precision":          round_summary["precision"],
                "recall":             round_summary["recall"],
                "f1":                 round_summary["f1"],
                "epsilon_spent":      round_summary["epsilon_spent"],
                "cumulative_epsilon": round_summary["cumulative_epsilon"],
                "duration_seconds":   round_summary["duration_seconds"],
                "active_clients":     round_summary["active_clients"],
                "bytes_total":        total_bytes,
                "client_statuses":    dict(sim_state["client_statuses"]),
                "client_accuracies":  dict(sim_state["client_accuracies"]),
                "servers":            aggregator.servers_to_dict(),
            })

            logger.info(
                f"R{round_num}/{total_rounds} global acc={global_accuracy:.4f} "
                f"loss={global_loss:.4f} Σε={cumulative_epsilon:.4f} "
                f"bytes={total_bytes}"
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


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    from config import sync_clients_from_db
    sync_clients_from_db()
    logger.info("FL MEDIC-NET heterogeneous API ready")
    yield


app = FastAPI(title="FL MEDIC-NET Python Service", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/fl/healthz")
async def health():
    return {"status": "ok", "runtime": "python", "torch_version": torch.__version__,
            "clients": len(ALL_CLIENTS), "servers": len(ALL_SERVERS)}


@app.get("/fl/config")
async def get_config():
    """Return the complete system configuration — clients, servers, hyperparams, privacy budget."""
    from config import sync_clients_from_db, ALL_CLIENTS, ALL_SERVERS
    if not ALL_CLIENTS:
        sync_clients_from_db()
        from config import ALL_CLIENTS # Re-import after sync
    
    _MODEL_META["total_clients"] = len(ALL_CLIENTS)
    
    from fl_client import TIER_CAPABILITY
    return JSONResponse(content={
        "total_rounds": sim_state.get("total_rounds", 30),
        "privacy_budget_limit": 10.0,
        "clients": [
            {
                "id": c.id,
                "tier": c.tier,
                "server_id": c.server_id,
                "cpu_limit": c.cpu_limit,
                "ram_limit_mb": c.ram_limit_mb,
                "batch_size": c.batch_size,
                "local_epochs": c.local_epochs,
                "model_variant": c.model_variant,
                "compression": c.compression,
                "bandwidth_mbps": c.bandwidth_mbps,
                "dropout_prob": c.dropout_prob,
                "freeze_stem": c.freeze_stem,
                "capability": TIER_CAPABILITY.get(c.tier, 0.5),
            }
            for c in ALL_CLIENTS
        ],
        "servers": [
            {"id": s.id, "name": s.name, "role": s.role, "client_ids": s.client_ids}
            for s in ALL_SERVERS
        ],
        "tier_capabilities": TIER_CAPABILITY,
        "hyperparams": {
            "c_clip": C_CLIP,
            "sigma": SIGMA,
            "mu": MU,
            "delta": DELTA,
            "tier_lr": TIER_LR,
            "sparsify_topk_ratio": SPARSIFY_TOPK_RATIO,
            "dirichlet_alpha": 0.3,
        },
        "model_meta": _MODEL_META,
    })


@app.get("/fl/status")
async def status():
    with _state_lock:
        return JSONResponse(content={**sim_state, **_MODEL_META})


@app.post("/fl/simulate")
async def start_simulation(total_rounds: int = 30):
    with _state_lock:
        if sim_state["status"] == "running":
            return JSONResponse({"error": "Already running"}, status_code=409)
        sim_state.update(_init_state())
        sim_state["total_rounds"] = total_rounds
        sim_state["started_at"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(target=run_simulation, args=(total_rounds,), daemon=True).start()
    return {"started": True, "message": f"Dual-server FL simulation launched ({total_rounds} rounds)"}


@app.post("/fl/reset")
async def reset():
    with _state_lock:
        if sim_state["status"] == "running":
            return JSONResponse({"error": "Cannot reset while running"}, status_code=409)
        sim_state.update(_init_state())
    return {"reset": True}


async def event_generator() -> AsyncGenerator[str, None]:
    q: queue.Queue = queue.Queue(maxsize=512)
    _subscribers.append(q)
    try:
        with _state_lock:
            snapshot = {**sim_state, **_MODEL_META}
        yield f"data: {json.dumps({'type': 'snapshot', 'data': snapshot})}\n\n"
        while True:
            try:
                # Run blocking q.get in a thread so the event loop stays free
                msg = await asyncio.to_thread(q.get, timeout=15)
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield ": heartbeat\n\n"
    finally:
        try:
            _subscribers.remove(q)
        except ValueError:
            pass


@app.post("/fl/compare")
async def compare_models(file: UploadFile = File(...)):
    """
    Run the same image through both the untrained baseline CNN and the trained FL global model.
    Returns a side-by-side comparison including Grad-CAM heatmaps for both.
    """
    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            return JSONResponse({"error": "Empty file"}, status_code=400)

        with _infer_lock:
            fl_model   = _global_model
            base_model = _baseline_model
            trained    = _model_trained

        def _run():
            torch.set_num_threads(1)  # prevent GIL contention with ThreadPoolExecutor
            tensor = preprocess_image(image_bytes)
            bl_label, bl_conf, bl_probs, bl_lat = predict(base_model, tensor)
            fl_label, fl_conf, fl_probs, fl_lat = predict(fl_model,   tensor)
            bl_cam = grad_cam_b64(base_model, tensor.clone(), image_bytes)
            fl_cam = grad_cam_b64(fl_model,   tensor.clone(), image_bytes)
            conf_delta = fl_conf - bl_conf
            return {
                "baseline": {
                    "label": bl_label, "confidence": bl_conf,
                    "probabilities": bl_probs, "latency_ms": bl_lat,
                    "gradcam_b64": bl_cam,
                },
                "fl_model": {
                    "label": fl_label, "confidence": fl_conf,
                    "probabilities": fl_probs, "latency_ms": fl_lat,
                    "gradcam_b64": fl_cam,
                },
                "delta": {
                    "confidence_improvement": round(conf_delta, 4),
                    "models_agree": fl_label == bl_label,
                    "fl_trained": trained,
                },
                "model_trained": trained,
                "warning": None if trained else (
                    "FL model has not been trained yet — both models use random weights. "
                    "Run the simulation first."
                ),
            }

        return JSONResponse(await run_in_threadpool(_run))

    except Exception as exc:
        logger.exception("Compare inference failed")
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.post("/fl/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Run inference on an uploaded medical image.
    Returns label, confidence, probability distribution, latency, and Grad-CAM heatmap.
    """
    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            return JSONResponse({"error": "Empty file"}, status_code=400)

        with _infer_lock:
            model = _global_model
            trained = _model_trained

        def _run():
            torch.set_num_threads(1)  # prevent GIL contention with ThreadPoolExecutor
            tensor = preprocess_image(image_bytes)
            label, confidence, probs, latency_ms = predict(model, tensor)
            cam_b64 = grad_cam_b64(model, tensor, image_bytes)
            r = {
                "label": label,
                "confidence": confidence,
                "probabilities": probs,
                "latency_ms": latency_ms,
                "gradcam_b64": cam_b64,
                "model_trained": trained,
            }
            if not trained:
                r["warning"] = (
                    "Model has not been trained yet. Run the simulation first for meaningful predictions."
                )
            return r

        return JSONResponse(content=await run_in_threadpool(_run))

    except Exception as exc:
        logger.exception("Inference failed")
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/fl/stream")
async def stream():
    return StreamingResponse(
        event_generator(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("FL_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
