"""Index ``dataset_member`` by frame for the matrix "Выборка" projection.

The matrix viewport asks "which выборки contain these viewport frames" on every
refresh; the composite primary key of ``dataset_member`` only covers the dataset
side, so a per-frame lookup would scan the whole membership table.
"""

from alembic import op

revision = "20261217_0020"
down_revision = "20261217_0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_dataset_member_frame", "dataset_member", ["frame_id"])


def downgrade() -> None:
    op.drop_index("ix_dataset_member_frame", table_name="dataset_member")
