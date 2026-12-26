"""Synthetic traffic simulation via the real detection pipeline.

Two modes:
- Bounded simulation run (Simulation Lab): a fixed number of synthetic flows
  for a chosen scenario is generated once and streamed through the detection
  engine in chunks so the UI can follow progress.
- Continuous synthetic monitoring: a background loop generates fresh synthetic
  flows at a configured rate until stopped or a duration limit is reached.

Everything produced here is clearly labelled synthetic (``source`` =
``synthetic_simulation`` or ``synthetic_monitoring``; ``ground_truth`` is stored
only for synthetic runs and is never used as a model input). No packets are
transmitted on any network by this module.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from ..core.error_log import record_error
from ..core.events import bus
from ..database.base import utcnow
from ..database.models import SimulationRun
from ..database.session import SessionLocal
from ..detection.engine import engine as detection_engine
from ..detection.rules import RuleState
from ..detection.types import new_id
from ..ml.synthetic import SCENARIOS, SCENARIO_KEYS, generate_scenario_flows
from .audit import audit
from .settings_service import get_all_settings, set_monitoring_mode

logger = logging.getLogger("nids.simulation")

SCENARIO_BY_KEY = {s["key"]: s for s in SCENARIOS}
_CONTINUOUS_FORBIDDEN = {"guided_demo"}

_state_lock = threading.RLock()
_state: dict[str, Any] = {
    "active": False,
    "kind": None,  # bounded | continuous
    "run_id": None,
    "stop_event": None,
    "thread": None,
    "started_at": None,
    "progress": 0,
    "stage": "idle",
    "scenario": None,
}


class SimulationBusyError(RuntimeError):
    """Raised when a simulation or live capture is already using the pipeline."""


class SimulationInputError(ValueError):
    """Raised for invalid simulation parameters."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_live_running() -> bool:
    try:
        from ..traffic.capture import capture_manager

        return capture_manager.status().get("status") in ("running", "starting", "stopping")
    except Exception:  # noqa: BLE001 - capture module is optional during early startup
        return False


def is_busy() -> bool:
    with _state_lock:
        return bool(_state["active"])


def active_run_id() -> str | None:
    with _state_lock:
        return _state["run_id"] if _state["active"] else None


def simulation_state() -> dict[str, Any]:
    with _state_lock:
        return {
            "active": bool(_state["active"]),
            "kind": _state["kind"],
            "run_id": _state["run_id"],
            "started_at": _state["started_at"],
            "progress": _state["progress"],
            "stage": _state["stage"],
            "scenario": _state["scenario"],
        }


def simulation_run_to_dict(run: SimulationRun) -> dict[str, Any]:
    scenario_meta = SCENARIO_BY_KEY.get(run.scenario, {})
    return {
        "id": run.id,
        "scenario": run.scenario,
        "scenario_name": scenario_meta.get("name", run.scenario),
        "label": run.label,
        "kind": run.kind,
        "status": run.status,
        "is_synthetic": True,
        "params": run.params or {},
        "records_generated": run.records_generated,
        "flows_processed": run.flows_processed,
        "benign_count": run.benign_count,
        "suspicious_count": run.suspicious_count,
        "malicious_count": run.malicious_count,
        "alerts_created": run.alerts_created,
        "true_positive": run.true_positive,
        "true_negative": run.true_negative,
        "false_positive": run.false_positive,
        "false_negative": run.false_negative,
        "metrics": run.metrics or {},
        "error": run.error,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "created_by": run.created_by,
    }


def _ground_truth_metrics(tp: int, tn: int, fp: int, fn: int) -> dict[str, Any]:
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "definition": (
            "Measured against synthetic ground-truth labels only (positive = any non-Benign scenario label; "
            "predicted positive = flow verdict suspicious or malicious). Synthetic results do not establish "
            "real-world detection performance."
        ),
        "flows_evaluated": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
    }


def _publish(run_id: str, payload: dict[str, Any]) -> None:
    bus.publish("simulation", {"run_id": run_id, **payload})


# ---------------------------------------------------------------------------
# Bounded simulation
# ---------------------------------------------------------------------------
def _validate_common(scenario: str, seed: Any, benign_ratio: Any) -> tuple[int, float]:
    if scenario not in SCENARIO_KEYS:
        raise SimulationInputError(f"Unknown scenario '{scenario}'. Valid scenarios: {', '.join(sorted(SCENARIO_KEYS))}.")
    if isinstance(seed, bool) or not isinstance(seed, (int, float)) or float(seed) != int(seed):
        raise SimulationInputError("seed must be an integer.")
    seed = int(seed)
    if not 0 <= seed <= 2**31 - 1:
        raise SimulationInputError("seed must be between 0 and 2147483647.")
    try:
        ratio = float(benign_ratio)
    except (TypeError, ValueError) as exc:
        raise SimulationInputError("benign_ratio must be a number.") from exc
    if not 0.05 <= ratio <= 0.95:
        raise SimulationInputError("benign_ratio must be between 0.05 and 0.95.")
    return seed, ratio


def start_bounded_simulation(
    db: Session,
    *,
    scenario: str,
    records: int,
    duration_seconds: float,
    rate_per_second: float,
    seed: int,
    benign_ratio: float,
    username: str | None,
) -> SimulationRun:
    seed, ratio = _validate_common(scenario, seed, benign_ratio)
    if not isinstance(records, int) or isinstance(records, bool) or not 1 <= records <= 5000:
        raise SimulationInputError("records must be an integer between 1 and 5000.")
    if not isinstance(duration_seconds, (int, float)) or not 1 <= float(duration_seconds) <= 3600:
        raise SimulationInputError("duration_seconds must be between 1 and 3600.")
    if not isinstance(rate_per_second, (int, float)) or not 0.1 <= float(rate_per_second) <= 200:
        raise SimulationInputError("rate_per_second must be between 0.1 and 200.")
    if _is_live_running():
        raise SimulationBusyError("A live capture session is running. Stop it before starting a simulation.")

    run_id = new_id("SIM")
    with _state_lock:
        if _state["active"]:
            raise SimulationBusyError("Another simulation is already running. Stop it or wait for it to finish.")
        _state.update(
            {
                "active": True,
                "kind": "bounded",
                "run_id": run_id,
                "stop_event": threading.Event(),
                "thread": None,
                "started_at": utcnow().isoformat(),
                "progress": 0,
                "stage": "Queued",
                "scenario": scenario,
            }
        )
        stop_event = _state["stop_event"]

    scenario_meta = SCENARIO_BY_KEY[scenario]
    run = SimulationRun(
        id=run_id,
        scenario=scenario,
        label=f"{scenario_meta['name']} ({records} synthetic flows)",
        kind="bounded",
        status="queued",
        params={
            "records": records,
            "duration_seconds": float(duration_seconds),
            "rate_per_second": float(rate_per_second),
            "seed": seed,
            "benign_ratio": ratio,
            "synthetic": True,
            "note": "Synthetic flows generated locally. The duration_seconds value is the simulated time span of the generated traffic.",
        },
        records_generated=records,
        started_at=utcnow(),
        created_by=username,
    )
    try:
        db.add(run)
        audit(
            db,
            "simulation.started",
            user=username,
            entity_type="simulation_run",
            entity_id=run_id,
            detail={"kind": "bounded", "scenario": scenario, "records": records, "seed": seed, "synthetic": True},
        )
        db.commit()
    except Exception:
        with _state_lock:
            _state.update({"active": False, "kind": None, "run_id": None, "stop_event": None, "stage": "idle"})
        raise

    thread = threading.Thread(
        target=_bounded_worker,
        args=(run_id, scenario, records, float(duration_seconds), float(rate_per_second), seed, ratio, username),
        daemon=True,
        name=f"sim-{run_id}",
    )
    with _state_lock:
        _state["thread"] = thread
    thread.start()
    return run


def _finish_state(run_id: str) -> None:
    with _state_lock:
        if _state["run_id"] == run_id:
            _state.update({"active": False, "kind": None, "run_id": None, "stop_event": None, "thread": None, "stage": "idle"})
            _state["progress"] = 0


def _bounded_worker(
    run_id: str,
    scenario: str,
    records: int,
    duration_seconds: float,
    rate_per_second: float,
    seed: int,
    benign_ratio: float,
    username: str | None,
) -> None:
    db = SessionLocal()
    with _state_lock:
        stop_event: threading.Event = _state["stop_event"]
    try:
        run = db.get(SimulationRun, run_id)
        if run is None:
            raise RuntimeError("Simulation run record disappeared.")
        run.status = "running"
        db.commit()
        set_monitoring_mode(db, "synthetic", f"Synthetic simulation - {SCENARIO_BY_KEY[scenario]['name']}", is_synthetic=True, source="synthetic_simulation")
        db.commit()
        _publish(run_id, {"status": "running", "progress": 0, "stage": "Generating synthetic flows", "kind": "bounded"})

        flows = generate_scenario_flows(
            scenario,
            n=records,
            duration_seconds=duration_seconds,
            seed=seed,
            benign_ratio=benign_ratio,
            now=utcnow(),
        )
        # Mark the run id on each flow so exports can link back to this run.
        for f in flows:
            f.source = "synthetic_simulation"
            f.simulation_run_id = run_id

        rule_state = RuleState()
        n = len(flows)
        n_chunks = max(1, min(20, n))
        chunk_size = int(math.ceil(n / n_chunks))
        pause = min(0.35, max(0.0, duration_seconds / max(n_chunks, 1) * 0.25))
        processed = 0
        benign = suspicious = malicious = 0
        alerts: set[str] = set()
        tp = tn = fp = fn = 0
        started = time.perf_counter()
        stopped = False

        for start in range(0, n, chunk_size):
            if stop_event.is_set():
                stopped = True
                break
            chunk = flows[start : start + chunk_size]
            batch = detection_engine.process(
                db,
                chunk,
                source="synthetic_simulation",
                window_context=True,
                rule_state=rule_state,
                persist=True,
                simulation_run_id=run_id,
                alert_scope=run_id,
            )
            for flow, result in zip(chunk, batch.results):
                processed += 1
                if result.verdict == "benign":
                    benign += 1
                elif result.verdict == "suspicious":
                    suspicious += 1
                else:
                    malicious += 1
                truth_positive = bool(flow.ground_truth and flow.ground_truth != "Benign")
                predicted_positive = result.verdict != "benign"
                if truth_positive and predicted_positive:
                    tp += 1
                elif not truth_positive and predicted_positive:
                    fp += 1
                elif truth_positive and not predicted_positive:
                    fn += 1
                else:
                    tn += 1
            alerts.update(batch.new_alert_ids)
            run = db.get(SimulationRun, run_id)
            if run is None:  # pragma: no cover - defensive
                break
            run.flows_processed = processed
            run.benign_count = benign
            run.suspicious_count = suspicious
            run.malicious_count = malicious
            run.alerts_created = len(alerts)
            run.true_positive, run.true_negative, run.false_positive, run.false_negative = tp, tn, fp, fn
            run.metrics = {"ground_truth": _ground_truth_metrics(tp, tn, fp, fn), "partial": True}
            db.commit()
            progress = int(round(100 * processed / n))
            with _state_lock:
                if _state["run_id"] == run_id:
                    _state["progress"] = progress
                    _state["stage"] = "Processing synthetic flows"
            _publish(
                run_id,
                {
                    "status": "running",
                    "kind": "bounded",
                    "progress": progress,
                    "stage": f"Processed {processed}/{n} synthetic flows",
                    "flows_processed": processed,
                    "alerts_created": len(alerts),
                },
            )
            if start + chunk_size < n and pause > 0:
                stop_event.wait(pause)

        run = db.get(SimulationRun, run_id)
        if run is None:
            return
        run.completed_at = utcnow()
        run.status = "stopped" if stopped else "completed"
        run.duration_seconds = None
        if stopped:
            run.metrics = {**(run.metrics or {}), "ground_truth": _ground_truth_metrics(tp, tn, fp, fn), "stopped_early": True}
        else:
            run.metrics = {
                "ground_truth": _ground_truth_metrics(tp, tn, fp, fn),
                "real_duration_seconds": round(time.perf_counter() - started, 3),
                "simulated_span_seconds": duration_seconds,
            }
        audit(
            db,
            "simulation.completed" if not stopped else "simulation.stopped",
            user=username,
            entity_type="simulation_run",
            entity_id=run_id,
            detail={
                "scenario": scenario,
                "records": records,
                "processed": processed,
                "alerts_created": len(alerts),
                "benign": benign,
                "suspicious": suspicious,
                "malicious": malicious,
                "status": run.status,
            },
        )
        db.commit()
        _publish(
            run_id,
            {
                "status": run.status,
                "kind": "bounded",
                "progress": int(round(100 * processed / n)),
                "stage": "Stopped by user" if stopped else "Completed",
                "flows_processed": processed,
                "alerts_created": len(alerts),
                "benign": benign,
                "suspicious": suspicious,
                "malicious": malicious,
            },
        )
    except Exception as exc:  # noqa: BLE001 - always surface failures
        logger.exception("Bounded simulation %s failed", run_id)
        try:
            db.rollback()
        except Exception:  # pragma: no cover
            pass
        message = str(exc)[:1000]
        try:
            run = db.get(SimulationRun, run_id)
            if run is not None:
                run.status = "failed"
                run.error = message
                run.completed_at = utcnow()
                audit(db, "simulation.failed", user=username, entity_type="simulation_run", entity_id=run_id, detail={"error": message}, level="error")
                db.commit()
        except Exception:  # pragma: no cover
            db.rollback()
        record_error("simulation", f"Simulation {run_id} failed: {message}")
        _publish(run_id, {"status": "failed", "kind": "bounded", "stage": "Failed", "error": message})
    finally:
        try:
            set_monitoring_mode(db, "idle", "Idle - no data source active", is_synthetic=False, source=None)
            db.commit()
        except Exception:  # pragma: no cover
            db.rollback()
        db.close()
        _finish_state(run_id)


# ---------------------------------------------------------------------------
# Continuous synthetic monitoring
# ---------------------------------------------------------------------------
def start_continuous_monitoring(
    db: Session,
    *,
    scenario: str,
    rate_per_second: float,
    duration_seconds: int,
    benign_ratio: float = 0.6,
    username: str | None,
) -> SimulationRun:
    if scenario in _CONTINUOUS_FORBIDDEN:
        raise SimulationInputError("The guided demo scenario is only available as a bounded simulation run.")
    if scenario not in SCENARIO_KEYS:
        raise SimulationInputError(f"Unknown scenario '{scenario}'.")
    if not isinstance(rate_per_second, (int, float)) or not 0.1 <= float(rate_per_second) <= 50:
        raise SimulationInputError("rate_per_second must be between 0.1 and 50.")
    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int) or not 0 <= duration_seconds <= 86400:
        raise SimulationInputError("duration_seconds must be an integer between 0 (until stopped) and 86400.")
    if not isinstance(benign_ratio, (int, float)) or not 0.05 <= float(benign_ratio) <= 0.95:
        raise SimulationInputError("benign_ratio must be between 0.05 and 0.95.")
    if _is_live_running():
        raise SimulationBusyError("A live capture session is running. Stop it before starting synthetic monitoring.")

    run_id = new_id("SIM")
    with _state_lock:
        if _state["active"]:
            raise SimulationBusyError("Another simulation is already running. Stop it or wait for it to finish.")
        _state.update(
            {
                "active": True,
                "kind": "continuous",
                "run_id": run_id,
                "stop_event": threading.Event(),
                "thread": None,
                "started_at": utcnow().isoformat(),
                "progress": 0,
                "stage": "Starting",
                "scenario": scenario,
            }
        )
    scenario_meta = SCENARIO_BY_KEY[scenario]
    run = SimulationRun(
        id=run_id,
        scenario=scenario,
        label=f"Continuous synthetic monitoring - {scenario_meta['name']}",
        kind="continuous",
        status="queued",
        params={
            "rate_per_second": float(rate_per_second),
            "duration_seconds": int(duration_seconds),
            "benign_ratio": float(benign_ratio),
            "synthetic": True,
        },
        started_at=utcnow(),
        created_by=username,
    )
    try:
        db.add(run)
        audit(
            db,
            "monitoring.started",
            user=username,
            entity_type="simulation_run",
            entity_id=run_id,
            detail={"kind": "continuous", "synthetic": True, "scenario": scenario, "rate_per_second": float(rate_per_second), "duration_seconds": int(duration_seconds)},
        )
        db.commit()
    except Exception:
        with _state_lock:
            _state.update({"active": False, "kind": None, "run_id": None, "stop_event": None, "stage": "idle"})
        raise
    thread = threading.Thread(
        target=_continuous_worker,
        args=(run_id, scenario, float(rate_per_second), int(duration_seconds), float(benign_ratio), username),
        daemon=True,
        name=f"monitor-{run_id}",
    )
    with _state_lock:
        _state["thread"] = thread
    thread.start()
    return run


def _continuous_worker(run_id: str, scenario: str, rate: float, duration_seconds: int, benign_ratio: float, username: str | None) -> None:
    db = SessionLocal()
    with _state_lock:
        stop_event: threading.Event = _state["stop_event"]
    started = time.monotonic()
    try:
        run = db.get(SimulationRun, run_id)
        if run is None:
            raise RuntimeError("Simulation run data disappeared.")
        run.status = "running"
        db.commit()
        set_monitoring_mode(db, "synthetic", f"Continuous synthetic monitoring - {SCENARIO_BY_KEY[scenario]['name']}", is_synthetic=True, source="synthetic_monitoring")
        db.commit()
        _publish(run_id, {"status": "running", "kind": "continuous", "stage": "Generating synthetic flows", "rate_per_second": rate})

        rule_state = RuleState()
        seed_counter = 1000 + (int(time.time()) % 100000)
        processed = benign = suspicious = malicious = 0
        alerts: set[str] = set()
        tp = tn = fp = fn = 0
        stopped = False
        tick = 0
        status = "completed"

        # Pace generation to the requested rate: poll every 50 ms and generate only
        # the number of flows that have become due according to elapsed wall-clock time.
        while True:
            now_mono = time.monotonic()
            elapsed = now_mono - started
            if stop_event.is_set():
                stopped = True
                break
            if duration_seconds > 0 and elapsed >= duration_seconds:
                break
            due = int(elapsed * rate) - processed
            if due <= 0:
                if stop_event.wait(0.05):
                    stopped = True
                    break
                continue
            count = min(due, 200)
            tick += 1
            span = max(count / rate, 0.25)
            now_dt = utcnow()
            flows = generate_scenario_flows(
                scenario,
                n=min(count, 200),
                duration_seconds=span,
                seed=(seed_counter + tick * 7919) & 0x7FFFFFFF,
                benign_ratio=benign_ratio,
                now=now_dt,
            )
            for f in flows:
                f.source = "synthetic_monitoring"
                f.simulation_run_id = run_id
            batch = detection_engine.process(
                db,
                flows,
                source="synthetic_monitoring",
                window_context=True,
                rule_state=rule_state,
                persist=True,
                simulation_run_id=run_id,
                alert_scope=run_id,
            )
            for flow, result in zip(flows, batch.results):
                processed += 1
                if result.verdict == "benign":
                    benign += 1
                elif result.verdict == "suspicious":
                    suspicious += 1
                else:
                    malicious += 1
                truth_positive = bool(flow.ground_truth and flow.ground_truth != "Benign")
                predicted_positive = result.verdict != "benign"
                if truth_positive and predicted_positive:
                    tp += 1
                elif not truth_positive and predicted_positive:
                    fp += 1
                elif truth_positive and not predicted_positive:
                    fn += 1
                else:
                    tn += 1
            alerts.update(batch.new_alert_ids)
            if tick % 2 == 0:
                run = db.get(SimulationRun, run_id)
                if run is not None:
                    run.records_generated = processed
                    run.flows_processed = processed
                    run.benign_count = benign
                    run.suspicious_count = suspicious
                    run.malicious_count = malicious
                    run.alerts_created = len(alerts)
                    run.true_positive, run.true_negative, run.false_positive, run.false_negative = tp, tn, fp, fn
                    run.metrics = {"ground_truth": _ground_truth_metrics(tp, tn, fp, fn), "partial": True, "elapsed_seconds": round(elapsed, 1)}
                    db.commit()
                _publish(
                    run_id,
                    {
                        "status": "running",
                        "kind": "continuous",
                        "stage": f"Monitoring - {processed} synthetic flows generated",
                        "flows_processed": processed,
                        "alerts_created": len(alerts),
                        "benign": benign,
                        "suspicious": suspicious,
                        "malicious": malicious,
                        "elapsed_seconds": round(elapsed, 1),
                        "duration_seconds": duration_seconds,
                    },
                )

        run = db.get(SimulationRun, run_id)
        if run is not None:
            run.completed_at = utcnow()
            run.status = "stopped" if stopped else "completed"
            run.records_generated = processed
            run.flows_processed = processed
            run.benign_count = benign
            run.suspicious_count = suspicious
            run.malicious_count = malicious
            run.alerts_created = len(alerts)
            run.true_positive, run.true_negative, run.false_positive, run.false_negative = tp, tn, fp, fn
            run.metrics = {
                "ground_truth": _ground_truth_metrics(tp, tn, fp, fn),
                "real_duration_seconds": round(time.monotonic() - started, 3),
                "stopped_by_user": stopped,
            }
            audit(
                db,
                "monitoring.stopped" if stopped else "monitoring.completed",
                user=username,
                entity_type="simulation_run",
                entity_id=run_id,
                detail={"scenario": scenario, "flow_count": processed, "alerts_created": len(alerts), "status": run.status, "synthetic": True},
            )
            db.commit()
        _publish(run_id, {"status": status if not stopped else "stopped", "kind": "continuous", "stage": "Stopped by user" if stopped else "Completed", "flows_processed": processed, "alerts_created": len(alerts), "benign": benign, "suspicious": suspicious, "malicious": malicious})
    except Exception as exc:  # noqa: BLE001
        logger.exception("Continuous synthetic monitoring %s failed", run_id)
        try:
            db.rollback()
        except Exception:  # pragma: no cover
            pass
        message = str(exc)[:1000]
        try:
            run = db.get(SimulationRun, run_id)
            if run is not None:
                run.status = "failed"
                run.error = message
                run.completed_at = utcnow()
                audit(db, "monitoring.failed", user=username, entity_type="simulation_run", entity_id=run_id, detail={"error": message}, level="error")
                db.commit()
        except Exception:  # pragma: no cover
            db.rollback()
        record_error("simulation", f"Continuous monitoring {run_id} failed: {message}")
        _publish(run_id, {"status": "failed", "kind": "continuous", "stage": "Failed", "error": message})
    finally:
        try:
            set_monitoring_mode(db, "idle", "Idle - no data source active", is_synthetic=False, source=None)
            db.commit()
        except Exception:  # pragma: no cover
            db.rollback()
        db.close()
        _finish_state(run_id)


def stop_simulation() -> bool:
    """Request the active simulation/monitoring loop to stop. Returns True if one was active."""
    with _state_lock:
        if not _state["active"] or _state["stop_event"] is None:
            return False
        _state["stop_event"].set()
        return True


def wait_for_idle(timeout: float = 30.0) -> bool:
    """Wait until no simulation is active (used by tests and graceful shutdown)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _state_lock:
            thread = _state["thread"]
            active = _state["active"]
        if not active:
            return True
        if thread is not None and not thread.is_alive():
            return not active
        time.sleep(0.05)
    return False
