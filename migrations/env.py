# Alembic environment: connects with the application's own engine settings.

from logging.config import fileConfig

from alembic import context
from sqlalchemy import text

import config.settings as cfg
from src.db.models import Base
from src.db.session import make_engine

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def url() -> str:
    # An explicit URL (tests, run_migrations) wins over the environment
    return config.get_main_option("sqlalchemy.url") or cfg.DATABASE_URL


def run_offline() -> None:
    # `alembic upgrade head --sql`: print the SQL instead of running it (for a DBA to review)
    context.configure(
        url=url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url().startswith("sqlite"),
    )
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    engine = make_engine(url())
    with engine.connect() as connection:
        # SQLite cannot ALTER most things: batch mode rebuilds the table instead
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=connection.dialect.name == "sqlite",
            compare_type=True,
        )
        with context.begin_transaction():
            if connection.dialect.name == "postgresql":
                # Several API replicas start together: this lock makes them migrate one after
                # another. The second one waits, then finds the schema already at head.
                # Released automatically when the transaction ends.
                connection.execute(text("SELECT pg_advisory_xact_lock(724100306)"))
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
