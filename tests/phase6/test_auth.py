# Authentication (JWT + rotating refresh tokens + OIDC account linking) and authorization (RBAC).

import uuid

import pytest

from tests.phase6.conftest import PASSWORD, auth, register


def test_first_account_is_admin_then_users(client):
    first = register(client, "admin@example.com")["_body"]["user"]
    second = register(client, "ana@example.com")["_body"]["user"]
    assert first["role"] == "admin" and second["role"] == "user"


def test_password_is_hashed_with_argon2_never_stored_plain(client):
    from src.db.repositories import UserRepository
    from src.db.session import session_scope

    register(client, "ana@example.com")
    with session_scope() as s:
        stored = UserRepository(s).by_email("ana@example.com").password_hash
    assert stored.startswith("$argon2id$") and PASSWORD not in stored


@pytest.mark.parametrize("password", ["short1A", "alllowercase123", "ALLUPPERCASE123", "NoDigitsHereAtAll"])
def test_weak_passwords_are_rejected(client, password):
    response = client.post("/api/v1/auth/register", json={"email": "x@example.com", "password": password})
    assert response.status_code == 422


def test_duplicate_email_is_a_conflict_case_insensitive(client):
    register(client, "ana@example.com")
    response = client.post("/api/v1/auth/register", json={"email": "ANA@example.com", "password": PASSWORD})
    assert response.status_code == 409


def test_login_and_me(client):
    register(client, "ana@example.com")
    response = client.post("/api/v1/auth/login", json={"email": "ana@example.com", "password": PASSWORD})
    assert response.status_code == 200
    token = response.json()["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200 and me.json()["email"] == "ana@example.com"


def test_wrong_password_and_unknown_email_give_the_same_401(client):
    register(client, "ana@example.com")
    wrong = client.post("/api/v1/auth/login", json={"email": "ana@example.com", "password": "Wrong-Pass-1"})
    unknown = client.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": PASSWORD})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"]


@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/v1/documents", "get"),
        ("/api/v1/conversations", "get"),
        ("/api/v1/auth/me", "get"),
        ("/api/v1/admin/users", "get"),
        ("/api/v1/research/status", "get"),
    ],
)
def test_protected_routes_need_a_token(client, path, method):
    response = getattr(client, method)(path)
    assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"


def test_garbage_and_wrongly_signed_tokens_are_rejected(client):
    import jwt

    register(client, "ana@example.com")
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401
    forged = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "type": "access",
            "aud": "researchlens-api",
            "iss": "researchlens",
            "exp": 9999999999,
        },
        "attacker-key",
        algorithm="HS256",
    )
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_expired_access_token_is_rejected(client):
    from src.db.repositories import UserRepository
    from src.db.session import session_scope
    from src.security.tokens import create_access_token

    register(client, "ana@example.com")
    with session_scope() as s:
        token, _ = create_access_token(UserRepository(s).by_email("ana@example.com"), minutes=-1)
    response = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401 and "expired" in response.json()["detail"].lower()


def test_refresh_rotates_and_reuse_revokes_the_whole_login(client):
    body = register(client, "ana@example.com")["_body"]
    first = body["refresh_token"]
    rotated = client.post("/api/v1/auth/refresh", json={"refresh_token": first})
    assert rotated.status_code == 200
    second = rotated.json()["refresh_token"]
    assert second != first
    # The old one again: looks stolen, so the whole family (including `second`) is revoked
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": first}).status_code == 401
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": second}).status_code == 401


def test_refresh_works_from_the_httponly_cookie(client):
    register(client, "ana@example.com")
    cookie = client.cookies.get("rl_refresh")
    assert cookie
    response = client.post("/api/v1/auth/refresh")
    assert response.status_code == 200 and response.json()["access_token"]


def test_cookie_flags(client):
    response = client.post("/api/v1/auth/register", json={"email": "ana@example.com", "password": PASSWORD})
    header = response.headers["set-cookie"].lower()
    assert "httponly" in header and "samesite=strict" in header and "path=/api/v1/auth" in header


def test_logout_revokes_the_refresh_token(client):
    body = register(client, "ana@example.com")["_body"]
    assert client.post("/api/v1/auth/logout", json={"refresh_token": body["refresh_token"]}).status_code == 204
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": body["refresh_token"]}).status_code == 401


def test_disabled_user_is_locked_out_immediately(client):
    admin = register(client, "admin@example.com")
    user = register(client, "ana@example.com")
    user_id = user["_body"]["user"]["id"]
    response = client.patch(f"/api/v1/admin/users/{user_id}", json={"is_active": False}, headers=auth(admin))
    assert response.status_code == 200
    # The access token is still unexpired, but the account is checked on every request
    assert client.get("/api/v1/auth/me", headers=auth(user)).status_code == 401
    assert (
        client.post("/api/v1/auth/refresh", json={"refresh_token": user["_body"]["refresh_token"]}).status_code == 401
    )


def test_rbac_users_cannot_use_admin_routes(client):
    register(client, "admin@example.com")
    user = register(client, "ana@example.com")
    for path in ("/api/v1/admin/users", "/api/v1/admin/stats", "/api/v1/admin/jobs", "/api/v1/admin/evaluations"):
        assert client.get(path, headers=auth(user)).status_code == 403


def test_admin_routes_work_for_admin_and_admin_cannot_demote_self(client):
    admin = register(client, "admin@example.com")
    assert client.get("/api/v1/admin/stats", headers=auth(admin)).json()["users"] == 1
    me = admin["_body"]["user"]["id"]
    assert client.patch(f"/api/v1/admin/users/{me}", json={"role": "user"}, headers=auth(admin)).status_code == 409


def test_role_change_applies_without_new_login(client):
    admin = register(client, "admin@example.com")
    user = register(client, "ana@example.com")
    assert client.get("/api/v1/admin/stats", headers=auth(user)).status_code == 403
    client.patch(f"/api/v1/admin/users/{user['_body']['user']['id']}", json={"role": "admin"}, headers=auth(admin))
    assert client.get("/api/v1/admin/stats", headers=auth(user)).status_code == 200


def test_auth_endpoints_are_rate_limited_per_ip(make_platform, stream_ollama, research_dir):
    import api.main
    from fastapi.testclient import TestClient

    app = api.main.create_app()
    api.main.start_platform(app, make_platform(limits="auth:3/60"))
    client = TestClient(app)
    codes = [
        client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "x"}).status_code
        for _ in range(5)
    ]
    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]
    limited = client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "x"})
    assert int(limited.headers["Retry-After"]) > 0


def test_registration_can_be_closed(client, monkeypatch):
    import config.settings as cfg

    monkeypatch.setattr(cfg, "ALLOW_REGISTRATION", False)
    response = client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD})
    assert response.status_code == 403


# --- OIDC account linking (the provider round trip itself needs a real identity provider) ---


def test_oidc_creates_links_and_refuses_takeover(db):
    from src.core.errors import Forbidden
    from src.db.repositories import UserRepository
    from src.db.session import session_scope
    from src.security.oidc import user_from_claims

    with session_scope() as s:
        new = user_from_claims(s, {"sub": "g-1", "email": "new@example.com", "email_verified": True}, "google")
        assert new.password_hash is None
        # The same subject again: the same user
        assert user_from_claims(s, {"sub": "g-1", "email": "changed@example.com"}, "google").id == new.id
        UserRepository(s).create("local@example.com", "hash")
    with session_scope() as s:
        # An UNVERIFIED email must not take over an existing local account
        with pytest.raises(Forbidden):
            user_from_claims(s, {"sub": "g-2", "email": "local@example.com", "email_verified": False}, "google")
    with session_scope() as s:
        linked = user_from_claims(s, {"sub": "g-3", "email": "local@example.com", "email_verified": True}, "google")
        assert linked.email == "local@example.com" and UserRepository(s).by_oauth("google", "g-3").id == linked.id


def test_oidc_routes_report_not_configured(client):
    assert client.get("/api/v1/auth/config").json()["oidc"] is False
    assert client.get("/api/v1/auth/oidc/login").status_code == 503


def test_production_refuses_unsafe_settings(monkeypatch):
    import api.main
    import config.settings as cfg

    monkeypatch.setattr(cfg, "ENVIRONMENT", "production")
    monkeypatch.setattr(cfg, "JWT_SECRET", "")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        api.main.check_production_settings()
    monkeypatch.setattr(cfg, "JWT_SECRET", "x" * 40)
    monkeypatch.setattr(cfg, "DATABASE_URL", "postgresql+psycopg://u@db/x")
    monkeypatch.setattr(cfg, "LEGACY_API", False)
    api.main.check_production_settings()
