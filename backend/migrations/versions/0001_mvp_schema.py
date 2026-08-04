"""Create and upgrade MVP schema.

Revision ID: 0001_mvp_schema
Revises:
Create Date: 2026-06-13
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_mvp_schema"
down_revision = None
branch_labels = None
depends_on = None


def _has_table(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _has_column(inspector: sa.Inspector, table_name: str, column_name: str) -> bool:
    if not _has_table(inspector, table_name):
        return False
    return any(column["name"] == column_name for column in inspector.get_columns(table_name))


def _add_column_if_missing(
    inspector: sa.Inspector,
    table_name: str,
    column: sa.Column,
) -> None:
    if not _has_column(inspector, table_name, column.name):
        op.add_column(table_name, column)


def upgrade() -> None:
    bind = op.get_bind()

    from app.extensions import db
    from app import models  # noqa: F401

    db.metadata.create_all(bind=bind)
    inspector = sa.inspect(bind)

    _add_column_if_missing(
        inspector,
        "users",
        sa.Column("email_confirmed", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    _add_column_if_missing(
        inspector,
        "licenses",
        sa.Column("license_type", sa.String(length=20), nullable=False, server_default="paid"),
    )
    _add_column_if_missing(
        inspector,
        "licenses",
        sa.Column("payment_provider", sa.String(length=30), nullable=True),
    )
    _add_column_if_missing(
        inspector,
        "licenses",
        sa.Column("payment_reference", sa.String(length=120), nullable=True),
    )
    _add_column_if_missing(
        inspector,
        "licenses",
        sa.Column("amount_cents", sa.Integer(), nullable=True),
    )
    _add_column_if_missing(
        inspector,
        "licenses",
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="USD"),
    )
    _add_column_if_missing(
        inspector,
        "auth_sessions",
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    _add_column_if_missing(
        inspector,
        "checkout_sessions",
        sa.Column("user_id", sa.String(length=36), nullable=True),
    )


def downgrade() -> None:
    # MVP baseline migration is intentionally non-destructive.
    pass
