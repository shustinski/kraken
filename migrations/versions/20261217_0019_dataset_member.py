"""Record which frames belong to each published dataset (выборка).

The matrix "Выборка" mode needs to know a dataset's composition without
reopening archives.  ``record_dataset_members`` writes these rows when a
``frames.dataset.prepare.v1`` publication is imported; the composite primary
key keeps re-imports idempotent.
"""

from alembic import op
import sqlalchemy as sa

revision = "20261217_0019"
down_revision = "20261214_0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_member",
        sa.Column("dataset_artifact_version_id", sa.Text, primary_key=True),
        sa.Column("frame_id", sa.Text, primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("dataset_member")
