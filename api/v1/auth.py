# /api/v1/auth: registration, login, token refresh, logout, current user, optional OIDC.
#
# Browser: the access token is kept in memory by the SPA (sent as "Authorization: Bearer");
# the refresh token is an httpOnly, SameSite=Strict cookie limited to /api/v1/auth, so page
# scripts cannot read it and other sites cannot send it. API clients get both in the body.

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse

import config.settings as cfg
from api.v1.deps import CurrentUser, current_user, rate_limit
from api.v1.schemas import LoginIn, RefreshIn, RegisterIn, TokenOut, UserOut
from src.core.errors import Forbidden, Unauthorized, Unavailable
from src.db.repositories import TokenRepository, UserRepository
from src.db.session import session_scope
from src.security import oidc, tokens
from src.security.passwords import hash_password, verify_password
from src.utils.logger import get_logger

log = get_logger("auth")
router = APIRouter(prefix="/auth", tags=["auth"])

COOKIE = "rl_refresh"
COOKIE_PATH = "/api/v1/auth"


def _set_cookie(response: Response, pair: tokens.TokenPair) -> None:
    response.set_cookie(
        COOKIE,
        pair.refresh_token,
        httponly=True,
        secure=cfg.COOKIE_SECURE,
        samesite="strict",
        path=COOKIE_PATH,
        max_age=cfg.REFRESH_TOKEN_DAYS * 86400,
    )


def _token_out(user, pair: tokens.TokenPair) -> TokenOut:
    return TokenOut(
        access_token=pair.access_token,
        expires_in=pair.expires_in,
        refresh_token=pair.refresh_token,
        user=UserOut.model_validate(user),
    )


@router.post("/register", response_model=TokenOut, status_code=201, dependencies=[rate_limit("auth", per_ip=True)])
def register(body: RegisterIn, request: Request, response: Response):
    if not cfg.ALLOW_REGISTRATION:
        raise Forbidden("Registration is closed.")
    with session_scope() as s:
        users = UserRepository(s)
        # The very first account becomes the administrator
        role = "admin" if users.count() == 0 else "user"
        user = users.create(body.email, hash_password(body.password), role=role, display_name=body.display_name)
        pair = tokens.issue_pair(TokenRepository(s), user, user_agent=request.headers.get("user-agent"))
        out = _token_out(user, pair)
    _set_cookie(response, pair)
    log.info("registered", extra={"fields": {"role": role}})
    return out


@router.post("/login", response_model=TokenOut, dependencies=[rate_limit("auth", per_ip=True)])
def login(body: LoginIn, request: Request, response: Response):
    with session_scope() as s:
        user = UserRepository(s).by_email(body.email)
        # Same message (and same hashing time) whether the email or the password is wrong
        if not verify_password(body.password, user.password_hash if user else None) or user is None:
            raise Unauthorized("Wrong email or password.")
        if not user.is_active:
            raise Forbidden("Account disabled.")
        user.last_login_at = datetime.now(timezone.utc)
        pair = tokens.issue_pair(TokenRepository(s), user, user_agent=request.headers.get("user-agent"))
        out = _token_out(user, pair)
    _set_cookie(response, pair)
    return out


@router.post("/refresh", response_model=TokenOut, dependencies=[rate_limit("auth", per_ip=True)])
def refresh(request: Request, response: Response, body: RefreshIn | None = None):
    token = (body.refresh_token if body else None) or request.cookies.get(COOKIE)
    if not token:
        raise Unauthorized("No refresh token.")
    with session_scope() as s:
        try:
            user, pair = tokens.rotate(TokenRepository(s), token, request.headers.get("user-agent"))
        except Unauthorized:
            # The family revocation of a reused token must be saved even though we refuse
            s.commit()
            response.delete_cookie(COOKIE, path=COOKIE_PATH)
            raise
        out = _token_out(user, pair)
    _set_cookie(response, pair)
    return out


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, body: RefreshIn | None = None):
    token = (body.refresh_token if body else None) or request.cookies.get(COOKIE)
    if token:
        with session_scope() as s:
            tokens.revoke(TokenRepository(s), token)
    response.delete_cookie(COOKIE, path=COOKIE_PATH)
    response.status_code = 204
    return response


@router.post("/logout-all", status_code=204)
def logout_all(response: Response, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        TokenRepository(s).revoke_user(user.id)
    response.delete_cookie(COOKIE, path=COOKIE_PATH)
    response.status_code = 204
    return response


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return UserOut.model_validate(UserRepository(s).get(user.id))


@router.get("/config")
def auth_config():
    return {
        "registration": cfg.ALLOW_REGISTRATION,
        "oidc": oidc.enabled(),
        "oidc_provider": cfg.OIDC_PROVIDER_NAME if oidc.enabled() else None,
        "password_min_length": cfg.PASSWORD_MIN_LENGTH,
    }


@router.get("/oidc/login")
async def oidc_login(request: Request):
    if not oidc.enabled():
        raise Unavailable("OIDC login is not configured.")
    redirect_uri = cfg.PUBLIC_URL.rstrip("/") + "/api/v1/auth/oidc/callback"
    return await oidc.client().authorize_redirect(request, redirect_uri)


@router.get("/oidc/callback")
async def oidc_callback(request: Request):
    if not oidc.enabled():
        raise Unavailable("OIDC login is not configured.")
    try:
        token = await oidc.client().authorize_access_token(request)  # checks state, nonce, signature
    except Exception as e:
        log.warning("oidc callback failed", extra={"fields": {"error": type(e).__name__}})
        raise Unauthorized("Login with the identity provider failed.") from e
    claims = token.get("userinfo") or {}
    with session_scope() as s:
        user = oidc.user_from_claims(s, claims)
        user.last_login_at = datetime.now(timezone.utc)
        pair = tokens.issue_pair(TokenRepository(s), user, user_agent=request.headers.get("user-agent"))
    # Back to the app; it calls /auth/refresh with the cookie to get an access token
    response = RedirectResponse(cfg.PUBLIC_URL.rstrip("/") + "/?login=oidc", status_code=302)
    _set_cookie(response, pair)
    return response
