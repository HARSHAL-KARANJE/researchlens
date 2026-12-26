# Alembic: upgrade, downgrade, upgrade again on a fresh database, and the migration must
# describe exactly the ORM models (no drift).

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from tests.conftest import ROOT

TABLES = {
    "users",
    "refresh_tokens",
    "oauth_accounts",
    "documents",
    "processing_jobs",
    "research_projects",
    "project_documents",
    "conversations",
    "messages",
    "feedback",
    "evaluation_runs",
    "alembic_version",
}


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    return config


def migrate_cycle(url: str):
    config = alembic_config(url)
    command.upgrade(config, "head")
    engine = create_engine(url)
    assert set(inspect(engine).get_table_names()) >= TABLES
    command.downgrade(config, "base")
    assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    command.upgrade(config, "head")
    from src.db.models import Base

    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    engine.dispose()
    return diff


def test_upgrade_downgrade_upgrade_sqlite(tmp_path):
    assert migrate_cycle(f"sqlite:///{(tmp_path / 'm.db').as_posix()}") == []


def test_constraints_exist(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    command.upgrade(alembic_config(url), "head")
    insp = inspect(create_engine(url))
    uniques = {u["name"] for u in insp.get_unique_constraints("documents")}
    assert {"uq_documents_owner_sha256", "uq_documents_owner_filename"} <= uniques
    fks = {(f["referred_table"], f["options"].get("ondelete")) for f in insp.get_foreign_keys("documents")}
    assert ("users", "CASCADE") in fks
    assert "ix_documents_owner_status" in {i["name"] for i in insp.get_indexes("documents")}


def test_offline_sql_can_be_generated_for_review(tmp_path, capsys):
    command.upgrade(alembic_config("postgresql+psycopg://user@localhost/db"), "head", sql=True)
    sql = capsys.readouterr().out
    assert "CREATE TABLE users" in sql and "REFERENCES users (id) ON DELETE CASCADE" in sql


def test_database_constraints_reject_bad_rows(db):
    import uuid

    from sqlalchemy.exc import IntegrityError

    from src.db.models import Document, User
    from src.db.session import session_scope

    with session_scope() as s:
        user = User(email="a@example.com", role="user")
        s.add(user)
    for bad in (dict(status="weird"), dict(owner_id=uuid.uuid4())):
        with pytest.raises(IntegrityError):
            with session_scope() as s:
                fields = dict(
                    owner_id=user.id, filename="x.pdf", sha256="a" * 64, size_bytes=1, object_key="k", status="queued"
                )
                fields.update(bad)
                s.add(Document(**fields))


@pytest.mark.integration
def test_upgrade_downgrade_upgrade_postgres():
    import os

    url = os.environ.get("RL_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("set RL_TEST_POSTGRES_URL to a disposable PostgreSQL database")
    assert migrate_cycle(url) == []
