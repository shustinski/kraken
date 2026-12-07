"""Persist idle compute profiles and associate active leases with their physical host."""

from alembic import op
import sqlalchemy as sa

revision = "20261206_0016"
down_revision = "20261203_0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "compute_host_profiles",
        sa.Column("host_id", sa.Text, primary_key=True),
        sa.Column("plugin_id", sa.Text, primary_key=True),
        sa.Column("token_id", sa.Text, nullable=False),
        sa.Column("hostname", sa.Text, nullable=False),
        sa.Column("hardware", sa.JSON, nullable=False),
        sa.Column("resources", sa.JSON, nullable=False),
        sa.Column("capabilities", sa.JSON, nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
    )
    op.add_column("background_jobs", sa.Column("lease_host_id", sa.Text))
    op.add_column("background_jobs", sa.Column("lease_resources", sa.JSON))
    op.add_column("agent_job_publications", sa.Column("compute_host_id", sa.Text))
    op.create_index(
        "ix_background_jobs_active_host",
        "background_jobs",
        ["lease_host_id", "lease_until"],
        postgresql_where=sa.text("state = 'leased' AND lease_host_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_column("agent_job_publications", "compute_host_id")
    op.drop_index("ix_background_jobs_active_host", table_name="background_jobs")
    op.drop_column("background_jobs", "lease_host_id")
    op.drop_column("background_jobs", "lease_resources")
    op.drop_table("compute_host_profiles")
