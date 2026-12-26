# FastAPI dependencies for /api/v1: the platform services, the logged-in user, roles and
# rate limits. Routes declare what they need; nothing reads global state directly.

from __future__ import annotations

import ipaddress
import uuid
from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import config.settings as cfg
from src.core.errors import Forbidden, RateLimited, Unauthorized
from src.db.repositories import UserRepository
from src.db.session import session_scope
from src.security.tokens import decode_access_token

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    id: uuid.UUID
    email: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def get_platform(request: Request):
    return request.app.state.platform


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> CurrentUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise Unauthorized("Not logged in.")
    claims = decode_access_token(credentials.credentials)
    try:
        user_id = uuid.UUID(claims["sub"])
    except ValueError as e:
        raise Unauthorized("Invalid access token.") from e
    # The user is loaded on every request: a disabled account or a changed role applies at once
    with session_scope() as s:
        user = UserRepository(s).get(user_id)
        if user is None or not user.is_active:
            raise Unauthorized("Account not found or disabled.")
        return CurrentUser(user.id, user.email, user.role)


def require_admin(user: CurrentUser = Depends(current_user)) -> CurrentUser:
    if not user.is_admin:
        raise Forbidden("Administrator role required.")
    return user


def _trusted(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    for entry in filter(None, (e.strip() for e in cfg.TRUSTED_PROXIES.split(","))):
        try:
            if address in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


def client_ip(request: Request) -> str:
    """The caller's IP. X-Forwarded-For is believed only when the direct peer is a trusted
    proxy (Nginx); otherwise anyone could pick their own IP and dodge the per-IP limit."""
    peer = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded and _trusted(peer):
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        # Walk from the nearest hop back, skipping our own proxies
        for hop in reversed(hops):
            if not _trusted(hop):
                return hop
        return hops[0] if hops else peer
    return peer


def _subject(request: Request) -> str:
    # Per user when a valid token is present, else per IP
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        try:
            return "u:" + decode_access_token(header[7:])["sub"]
        except Exception:
            pass
    return "ip:" + client_ip(request)


def rate_limit(name: str, per_ip: bool = False):
    def check(request: Request) -> None:
        limiter = request.app.state.platform.limiter
        subject = "ip:" + client_ip(request) if per_ip else _subject(request)
        decision = limiter.check(name, subject)
        request.state.rate_limit = decision
        if not decision.allowed:
            raise RateLimited("Too many requests; slow down.", retry_after=decision.retry_after, limit=decision.limit)

    return Depends(check)
