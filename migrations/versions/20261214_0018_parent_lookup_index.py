"""Make the parent-lookup index usable for every ``projections_current`` query.

Two sequential-scan defects slowed every active-version write (image
preparation, artifact adds) super-linearly:

* ``ix_projections_current_parent_active`` was declared ``WHERE active`` while
  the application filters with SQLAlchemy ``column.active.is_(True)``, rendered
  ``active IS true``.  PostgreSQL would not prove that the bare ``active`` index
  predicate is implied, so active-version reads fell back to a seq scan.
* The same query path also deactivates the previous version with
  ``UPDATE ... WHERE kind = ? AND parent_id = ?`` (no ``active`` predicate),
  which can never use a partial index and therefore also seq-scanned.

A plain ``(kind, parent_id)`` index serves both shapes (``active`` becomes an
index recheck), so the partial predicate is dropped entirely.
"""

from alembic import op

revision = "20261214_0018"
down_revision = "20261207_0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("ix_projections_current_parent_active", table_name="projections_current")
    op.create_index(
        "ix_projections_current_parent_active",
        "projections_current",
        ["kind", "parent_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_projections_current_parent_active", table_name="projections_current")
    op.create_index(
        "ix_projections_current_parent_active",
        "projections_current",
        ["kind", "parent_id"],
        postgresql_where="active",
    )
