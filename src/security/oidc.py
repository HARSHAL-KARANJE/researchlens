# Optional OAuth 2.0 / OpenID Connect login (Authlib), for any provider with a discovery
# document (Google, Microsoft Entra, GitHub via an OIDC bridge, Keycloak, Auth0, ...).
#
# Flow (authorization code + PKCE, state and nonce checked by Authlib):
#   browser -> GET /api/v1/auth/oidc/login -> provider login page
#   provider -> GET /api/v1/auth/oidc/callback?code=...  -> we exchange the code for an ID
#   token, verify it, and find or create the user -> refresh cookie -> redirect to the app
#
# Off unless OIDC_ISSUER, OIDC_CLIENT_ID and OIDC_CLIENT_SECRET are set.

from __future__ import annotations

from sqlalchemy.orm import Session

import config.settings as cfg
from src.core.errors import Forbidden, Unauthorized
from src.db.models import User
from src.db.repositories import UserRepository

_oauth = None


def enabled() -> bool:
    return bool(cfg.OIDC_ISSUER and cfg.OIDC_CLIENT_ID and cfg.OIDC_CLIENT_SECRET)


def client():
    """The Authlib client, registered on first use (it fetches the discovery document)."""
    global _oauth
    if _oauth is None:
        from authlib.integrations.starlette_client import OAuth

        _oauth = OAuth()
        _oauth.register(
            name=cfg.OIDC_PROVIDER_NAME,
            server_metadata_url=cfg.OIDC_ISSUER.rstrip("/") + "/.well-known/openid-configuration",
            client_id=cfg.OIDC_CLIENT_ID,
            client_secret=cfg.OIDC_CLIENT_SECRET,
            client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"},
        )
    return getattr(_oauth, cfg.OIDC_PROVIDER_NAME)


def user_from_claims(session: Session, claims: dict, provider: str | None = None) -> User:
    """Find or create the local user for verified ID-token claims.

    - a known (provider, subject) pair -> that user
    - else a verified email of an existing account -> link it to that account
    - else a new account with no password (it can only log in through the provider)
    An unverified email is never used to take over an existing account."""
    provider = provider or cfg.OIDC_PROVIDER_NAME
    subject = str(claims.get("sub") or "")
    if not subject:
        raise Unauthorized("The identity provider sent no subject.")
    users = UserRepository(session)
    user = users.by_oauth(provider, subject)
    if user is not None:
        if not user.is_active:
            raise Forbidden("Account disabled.")
        return user

    email = (claims.get("email") or "").strip().lower()
    verified = claims.get("email_verified") in (True, "true", "True", 1)
    if not email:
        raise Unauthorized("The identity provider sent no email.")
    existing = users.by_email(email)
    if existing is not None:
        if not verified:
            raise Forbidden("This email belongs to an existing account and the provider has not verified it.")
        if not existing.is_active:
            raise Forbidden("Account disabled.")
        users.link_oauth(existing, provider, subject, email)
        return existing
    if not cfg.ALLOW_REGISTRATION:
        raise Forbidden("Registration is closed.")
    user = users.create(email, None, display_name=claims.get("name"))
    users.link_oauth(user, provider, subject, email)
    return user
