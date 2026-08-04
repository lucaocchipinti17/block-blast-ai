"""Link completed checkout sessions to granted licenses.

Revision ID: 0002_stripe_checkout_link
Revises: 0001_mvp_schema
Create Date: 2026-06-13
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_stripe_checkout_link"
down_revision = "0001_mvp_schema"
branch_labels = None
depends_on = None


def _has_column(inspector: sa.Inspector, table_name: str, column_name: str) -> bool:
    return any(column["name"] == column_name for column in inspector.get_columns(table_name))


def _has_index(inspector: sa.Inspector, table_name: str, index_name: str) -> bool:
    return any(index["name"] == index_name for index in inspector.get_indexes(table_name))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not _has_column(inspector, "checkout_sessions", "license_id"):
        op.add_column("checkout_sessions", sa.Column("license_id", sa.String(length=36), nullable=True))

    inspector = sa.inspect(bind)
    if not _has_index(inspector, "checkout_sessions", "ix_checkout_sessions_license_id"):
        op.create_index("ix_checkout_sessions_license_id", "checkout_sessions", ["license_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if _has_index(inspector, "checkout_sessions", "ix_checkout_sessions_license_id"):
        op.drop_index("ix_checkout_sessions_license_id", table_name="checkout_sessions")
    if _has_column(inspector, "checkout_sessions", "license_id"):
        op.drop_column("checkout_sessions", "license_id")
