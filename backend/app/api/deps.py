"""Shared API dependencies: database session, JWT authentication, RBAC, client IP."""
from __future__ import annotations

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..core.security import decode_access_token
from ..database.models import User
from ..database.session import get_db

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token obtained from /api/v1/auth/login")

DbSession = Annotated[Session, Depends(get_db)]


def _unauthorized(message: str = "Authentication required.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=message,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: DbSession,
) -> User:
    if credentials is None or not credentials.credentials:
        raise _unauthorized("Authentication required. Sign in first.")
    if credentials.scheme.lower() != "bearer":
        raise _unauthorized("Unsupported authentication scheme.")
    try:
        payload = decode_access_token(credentials.credentials)
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Your session has expired. Sign in again.") from None
    except jwt.PyJWTError:
        raise _unauthorized("Invalid authentication token.") from None
    if payload.get("type") != "access":
        raise _unauthorized("Invalid token type.")
    username = payload.get("sub")
    if not isinstance(username, str) or not username:
        raise _unauthorized("Invalid token subject.")
    user = db.query(User).filter(User.username == username).first()
    if user is None or not user.is_active:
        raise _unauthorized("Account is inactive or no longer exists.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator role required for this action.")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def user_to_dict(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "is_admin": user.role == "admin",
        "created_at": user.created_at,
        "last_login_at": user.last_login_at,
    }
