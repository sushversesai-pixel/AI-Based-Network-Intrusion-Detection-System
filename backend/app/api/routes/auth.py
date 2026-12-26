"""Authentication, first-run administrator setup, profile and user administration."""
from __future__ import annotations

import threading

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...core.rate_limit import rate_limit
from ...core.security import (
    create_access_token,
    hash_password,
    validate_password_strength,
    verify_password,
)
from ...database.base import utcnow
from ...database.models import User
from ...database.session import get_db
from ...schemas.requests import (
    ChangePasswordRequest,
    CreateUserRequest,
    LoginRequest,
    ProfileUpdateRequest,
    SetupRequest,
    UpdateUserRequest,
)
from ...services.audit import audit
from ..deps import AdminUser, CurrentUser, DbSession, client_ip, user_to_dict

router = APIRouter(tags=["auth"])

_setup_lock = threading.Lock()
# Pre-computed hash used to equalise timing when a username does not exist.
_DUMMY_HASH = hash_password("nids-sentinel-dummy-password")

PASSWORD_POLICY = {
    "min_length": 10,
    "max_bytes": 72,
    "requirements": ["At least 10 characters", "At least one lowercase letter", "At least one uppercase letter", "At least one digit"],
}


def _auth_response(user: User, *, message: str | None = None) -> dict:
    token, expires = create_access_token(user.username, user.role)
    payload = {"access_token": token, "token_type": "bearer", "expires_at": expires, "user": user_to_dict(user)}
    if message:
        payload["message"] = message
    return payload


@router.get("/auth/setup-status")
def setup_status(db: DbSession) -> dict:
    count = int(db.query(func.count(User.id)).scalar() or 0)
    return {"setup_required": count == 0, "user_count": count, "password_policy": PASSWORD_POLICY}


@router.post("/auth/setup", dependencies=[Depends(rate_limit("setup", 10, 60))], status_code=status.HTTP_201_CREATED)
def initial_setup(body: SetupRequest, request: Request, db: DbSession) -> dict:
    from ...config import get_settings
    if get_settings().is_public_demo:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Initial administrator setup is disabled in the public demonstration.")
    with _setup_lock:
        existing = int(db.query(func.count(User.id)).scalar() or 0)
        if existing > 0:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Initial setup has already been completed. Sign in instead.")
        errors = validate_password_strength(body.password)
        if errors:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(errors))
        user = User(
            username=body.username.strip(),
            email=(body.email or "").strip() or None,
            full_name=(body.full_name or "").strip() or None,
            password_hash=hash_password(body.password),
            role="admin",
            is_active=True,
            created_at=utcnow(),
            last_login_at=utcnow(),
        )
        db.add(user)
        audit(
            db,
            "auth.setup_completed",
            user=user.username,
            entity_type="user",
            entity_id=str(user.id),
            detail={"role": "admin", "first_run": True},
            ip_address=client_ip(request),
        )
        db.commit()
        db.refresh(user)
    return _auth_response(user, message="Administrator account created.")


@router.post("/auth/login", dependencies=[Depends(rate_limit("login", 15, 60))])
def login(body: LoginRequest, request: Request, db: DbSession) -> dict:
    username = body.username.strip()
    user: User | None = db.query(User).filter(User.username == username).first()
    if user is None:
        verify_password(body.password, _DUMMY_HASH)
        audit(db, "auth.login_failed", user=username[:64] or None, detail={"reason": "invalid_credentials"}, ip_address=client_ip(request), level="warning")
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.", headers={"WWW-Authenticate": "Bearer"})
    if not verify_password(body.password, user.password_hash):
        audit(db, "auth.login_failed", user=user.username, entity_type="user", entity_id=str(user.id), detail={"reason": "invalid_credentials"}, ip_address=client_ip(request), level="warning")
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.", headers={"WWW-Authenticate": "Bearer"})
    if not user.is_active:
        audit(db, "auth.login_failed", user=user.username, entity_type="user", entity_id=str(user.id), detail={"reason": "inactive_account"}, ip_address=client_ip(request), level="warning")
        db.commit()
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This account has been deactivated. Contact an administrator.")
    user.last_login_at = utcnow()
    audit(db, "auth.login", user=user.username, entity_type="user", entity_id=str(user.id), detail={"role": user.role}, ip_address=client_ip(request))
    db.commit()
    db.refresh(user)
    return _auth_response(user)


@router.get("/auth/me")
def me(user: CurrentUser) -> dict:
    return {"user": user_to_dict(user), "password_policy": PASSWORD_POLICY}


@router.patch("/auth/me")
def update_profile(body: ProfileUpdateRequest, user: CurrentUser, db: DbSession) -> dict:
    if body.email is not None:
        user.email = body.email.strip()[:255] or None
    if body.full_name is not None:
        user.full_name = body.full_name.strip()[:120] or None
    audit(db, "user.profile_updated", user=user.username, entity_type="user", entity_id=str(user.id), detail={"fields": [k for k, v in body.model_dump().items() if v is not None]})
    db.commit()
    db.refresh(user)
    return {"user": user_to_dict(user)}


@router.post("/auth/change-password")
def change_password(body: ChangePasswordRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")
    errors = validate_password_strength(body.new_password)
    if errors:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(errors))
    if verify_password(body.new_password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="New password must be different from the current password.")
    user.password_hash = hash_password(body.new_password)
    audit(db, "auth.password_changed", user=user.username, entity_type="user", entity_id=str(user.id), detail={}, ip_address=client_ip(request))
    db.commit()
    return {"ok": True, "message": "Password changed. Previously issued tokens remain valid until they expire."}


# ---------------------------------------------------------------------------
# User administration (admin only)
# ---------------------------------------------------------------------------
@router.get("/users")
def list_users(_: AdminUser, db: DbSession) -> dict:
    users = db.query(User).order_by(User.id.asc()).all()
    return {"items": [user_to_dict(u) for u in users], "total": len(users)}


@router.post("/users", status_code=status.HTTP_201_CREATED)
def create_user(body: CreateUserRequest, request: Request, admin: AdminUser, db: DbSession) -> dict:
    username = body.username.strip()
    if db.query(User).filter(func.lower(User.username) == username.lower()).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="A user with that username already exists.")
    errors = validate_password_strength(body.password)
    if errors:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(errors))
    user = User(
        username=username,
        email=(body.email or "").strip() or None,
        full_name=(body.full_name or "").strip() or None,
        password_hash=hash_password(body.password),
        role=body.role,
        is_active=True,
        created_at=utcnow(),
    )
    db.add(user)
    db.flush()
    audit(db, "user.created", user=admin.username, entity_type="user", entity_id=str(user.id), detail={"username": username, "role": body.role}, ip_address=client_ip(request))
    db.commit()
    db.refresh(user)
    return {"user": user_to_dict(user)}


def _active_admin_count(db: Session) -> int:
    return int(db.query(func.count(User.id)).filter(User.role == "admin", User.is_active.is_(True)).scalar() or 0)


@router.patch("/users/{user_id}")
def update_user(user_id: int, body: UpdateUserRequest, request: Request, admin: AdminUser, db: DbSession) -> dict:
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No changes supplied.")
    demoting = "role" in changes and changes["role"] is not None and changes["role"] != target.role
    deactivating = "is_active" in changes and changes["is_active"] is False
    if target.id == admin.id and deactivating:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="You cannot deactivate your own account.")
    if target.role == "admin" and target.is_active and (deactivating or (demoting and changes.get("role") != "admin")):
        if _active_admin_count(db) <= 1:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one active administrator account must remain.")
    detail: dict = {}
    if "role" in changes and changes["role"] is not None:
        target.role = changes["role"]
        detail["role"] = target.role
    if "is_active" in changes and changes["is_active"] is not None:
        target.is_active = bool(changes["is_active"])
        detail["is_active"] = target.is_active
    if "email" in changes:
        target.email = (changes["email"] or "").strip()[:255] or None
        detail["email_changed"] = True
    if "full_name" in changes:
        target.full_name = (changes["full_name"] or "").strip()[:120] or None
        detail["full_name_changed"] = True
    if "password" in changes and changes["password"] is not None:
        errors = validate_password_strength(changes["password"])
        if errors:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=" ".join(errors))
        target.password_hash = hash_password(changes["password"])
        detail["password_reset"] = True
    audit(db, "user.updated", user=admin.username, entity_type="user", entity_id=str(target.id), detail={"username": target.username, **detail}, ip_address=client_ip(request))
    db.commit()
    db.refresh(target)
    return {"user": user_to_dict(target)}


@router.get("/users/password-policy")
def password_policy(_: AdminUser) -> dict:
    return PASSWORD_POLICY
