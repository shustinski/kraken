"""Index project-scoped blob and assigned work lookups."""

from alembic import op

revision = "20261203_0014"
down_revision = "20261203_0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""CREATE INDEX ix_project_blob_digest ON projections_current
        (project_id, (payload #>> '{blob,sha256}')) WHERE kind = 'artifact_version'""")
    op.execute("""CREATE INDEX ix_project_work_assignee ON projections_current
        (project_id, (payload ->> 'assignee_id')) WHERE kind = 'work_order'""")
    op.execute("""CREATE INDEX ix_project_work_key ON projections_current
        (project_id, (payload ->> 'idempotency_key')) WHERE kind = 'work_order'""")


def downgrade() -> None:
    for name in ("ix_project_work_key", "ix_project_work_assignee", "ix_project_blob_digest"):
        op.drop_index(name, table_name="projections_current")
