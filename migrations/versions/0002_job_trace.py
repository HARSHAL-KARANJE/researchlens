"""processing_jobs.trace: the ingestion workflow trace (one entry per step), shown live in
the UI. Nullable: jobs created before this migration simply have no trace.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-26 12:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("trace", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.drop_column("trace")
