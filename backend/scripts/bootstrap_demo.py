"""Prepare a reproducible demonstration dataset and a demo model.

Idempotent: if an active, loadable model already exists, nothing is changed.
No user account is created here - the first-run administrator is created in
the web UI (or via POST /api/v1/auth/setup).

Run from the project root:
    .venv/Scripts/python.exe backend/scripts/bootstrap_demo.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database.base import utcnow  # noqa: E402
from app.database.migrations import run_migrations  # noqa: E402
from app.database.models import Dataset, ModelRecord, TrainingRun, User  # noqa: E402
from app.database.session import SessionLocal, engine  # noqa: E402
from app.services.dataset_service import generate_synthetic_dataset  # noqa: E402
from app.services.model_service import (  # noqa: E402
    activate_model,
    active_model_summary,
    start_training,
)
from app.services.settings_service import ensure_default_rules, ensure_default_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    settings.ensure_directories()
    run_migrations(engine)
    db = SessionLocal()
    try:
        ensure_default_settings(db)
        ensure_default_rules(db)
        db.commit()

        # Public demo: seed a restricted demo administrator from env vars (if provided).
        import os
        demo_user = os.environ.get("NIDS_DEMO_ADMIN_USERNAME", "").strip()
        demo_pass = os.environ.get("NIDS_DEMO_ADMIN_PASSWORD", "").strip()
        if demo_user and demo_pass:
            if db.query(User).filter(User.username == demo_user).first() is None:
                from app.core.security import hash_password, validate_password_strength
                errs = validate_password_strength(demo_pass)
                if not errs:
                    u = User(username=demo_user, password_hash=hash_password(demo_pass), role="admin", is_active=True, created_at=utcnow())
                    db.add(u)
                    db.commit()
                    print(f"[bootstrap] Seeded demo admin user '{demo_user}'")

        active = active_model_summary(db)
        if active.get("available"):
            print(f"[bootstrap] Active model already ready: {active.get('label')} ({active.get('id')})")
            return 0

        dataset = (
            db.query(Dataset)
            .filter(Dataset.is_synthetic.is_(True), Dataset.status == "validated")
            .order_by(Dataset.created_at.desc())
            .first()
        )
        if dataset is None:
            dataset = generate_synthetic_dataset(
                db,
                n=4000,
                seed=42,
                name="Demo synthetic dataset (n=4000, seed=42)",
                description="Reproducible synthetic network-flow dataset generated locally by setup. Synthetic only - not real traffic.",
                created_by="setup",
            )
            print(f"[bootstrap] Created demo dataset {dataset.id} ({dataset.row_count} rows, {dataset.feature_count} features)")
        else:
            print(f"[bootstrap] Reusing synthetic dataset {dataset.id} ({dataset.name})")

        run = start_training(
            db,
            dataset_id=dataset.id,
            algorithm="random_forest",
            hyperparams={"n_estimators": 80, "max_depth": 16, "min_samples_leaf": 1},
            username="setup",
        )
        run_id = run.id
        print(f"[bootstrap] Training demo Random Forest (run {run_id}) ...")

        deadline = time.time() + 300.0
        status = "running"
        while time.time() < deadline:
            db.expire_all()
            row = db.get(TrainingRun, run_id)
            if row is not None and row.status in ("completed", "failed"):
                status = row.status
                break
            time.sleep(0.5)

        db.expire_all()
        row = db.get(TrainingRun, run_id)
        if row is None or status != "completed" or not row.model_id:
            error = getattr(row, "error", None) or "training did not complete in time"
            print(f"[bootstrap] ERROR: demo model training failed: {error}", file=sys.stderr)
            return 1

        model = activate_model(db, row.model_id, "setup")
        model_row = db.get(ModelRecord, model.id)
        metrics = (model_row.metrics if model_row is not None else {}) or {}
        print(f"[bootstrap] Activated demo model {model.name} ({model.id})")
        print(
            "[bootstrap] Test metrics (synthetic data only): "
            f"accuracy={metrics.get('accuracy', 0):.4f} "
            f"macro_f1={metrics.get('f1_macro', 0):.4f} "
            f"binary_recall={metrics.get('recall_binary', 0):.4f} "
            f"fpr={metrics.get('false_positive_rate', 0):.4f}"
        )
        print("[bootstrap] Reminder: synthetic metrics do not establish real-world detection performance.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
