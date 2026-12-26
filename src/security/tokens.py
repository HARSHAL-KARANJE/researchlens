# JWT access tokens and rotating refresh tokens.
#
# Access token: a signed JWT (HS256), valid ACCESS_TOKEN_MINUTES. Stateless: the API checks
#   the signature and expiry, then loads the user (so a deactivated user is locked out at once).
# Refresh token: a random 256-bit string, valid REFRESH_TOKEN_DAYS, stored only as a SHA-256
#   hash. Every refresh REPLACES it (rotation). If an already-used refresh token comes back,
#   someone copied it: the whole login (its "family") is revoked.

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

import config.settings as cfg
from src.core.errors import Unauthorized
from src.db.models import RefreshToken, User
from src.db.repositories import TokenRepository, utcnow
from src.utils.logger import get_logger

log = get_logger("auth")

ISSUER = "researchlens"
AUDIENCE = "researchlens-api"

_dev_secret: str | None = None


def secret() -> str:
    """The signing key. Production refuses to run without one (see api/app.py); in
    development a random key is made per process (logins end when the server restarts)."""
    global _dev_secret
    if cfg.JWT_SECRET:
        return cfg.JWT_SECRET
    if _dev_secret is None:
        _dev_secret = secrets.token_urlsafe(48)
        log.warning("jwt secret not set: using a random per-process key (development only)")
    return _dev_secret


def create_access_token(user: User, minutes: int | None = None) -> tuple[str, int]:
    lifetime = minutes if minutes is not None else cfg.ACCESS_TOKEN_MINUTES
    issued = datetime.now(timezone.utc)
    claims = {
        "sub": str(user.id),
        "role": user.role,
        "type": "access",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": issued,
        "nbf": issued,
        "exp": issued + timedelta(minutes=lifetime),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, secret(), algorithm=cfg.JWT_ALGORITHM), lifetime * 60


def decode_access_token(token: str) -> dict:
    try:
        claims = jwt.decode(
            token,
            secret(),
            algorithms=[cfg.JWT_ALGORITHM],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "sub", "type"]},
        )
    except jwt.ExpiredSignatureError as e:
        raise Unauthorized("Access token expired.") from e
    except jwt.PyJWTError as e:
        raise Unauthorized("Invalid access token.") from e
    if claims.get("type") != "access":
        raise Unauthorized("Not an access token.")
    return claims


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass
class TokenPair:
    access_token: str
    expires_in: int
    refresh_token: str
    refresh_expires_at: datetime


def issue_pair(
    tokens: TokenRepository, user: User, family_id: uuid.UUID | None = None, user_agent: str | None = None
) -> TokenPair:
    refresh = secrets.token_urlsafe(32)
    expires = utcnow() + timedelta(days=cfg.REFRESH_TOKEN_DAYS)
    tokens.add(
        RefreshToken(
            user_id=user.id,
            family_id=family_id or uuid.uuid4(),
            token_hash=hash_token(refresh),
            expires_at=expires,
            user_agent=(user_agent or "")[:255] or None,
        )
    )
    access, lifetime = create_access_token(user)
    return TokenPair(access, lifetime, refresh, expires)


def rotate(tokens: TokenRepository, refresh_token: str, user_agent: str | None = None) -> tuple[User, TokenPair]:
    stored = tokens.by_hash(hash_token(refresh_token))
    if stored is None:
        raise Unauthorized("Invalid refresh token.")
    if stored.revoked_at is not None:
        # Reuse of a rotated (or logged-out) token: treat the whole login as stolen
        revoked = tokens.revoke_family(stored.family_id)
        log.warning("refresh token reuse", extra={"fields": {"family_revoked": revoked}})
        raise Unauthorized("Refresh token was already used; please log in again.")
    if not tokens.is_usable(stored):
        raise Unauthorized("Refresh token expired.")
    user = tokens.s.get(User, stored.user_id)
    if user is None or not user.is_active:
        raise Unauthorized("Account disabled.")
    tokens.revoke(stored)
    return user, issue_pair(tokens, user, stored.family_id, user_agent)


def revoke(tokens: TokenRepository, refresh_token: str) -> bool:
    stored = tokens.by_hash(hash_token(refresh_token))
    if stored is None or stored.revoked_at is not None:
        return False
    tokens.revoke_family(stored.family_id)
    return True
