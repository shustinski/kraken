"""Keep the account's own directory memberships from its last LDAP sign-in."""

import sqlalchemy as sa
from alembic import op

revision = "20261207_0017"
down_revision = "20261206_0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("principals", sa.Column("directory_affiliations", sa.JSON, nullable=True))
    op.execute(
        "CREATE INDEX ix_domain_events_project_actor_recent ON domain_events "
        "(project_id, (actor ->> 'principal_id'), recorded_at DESC, position DESC)"
    )


def downgrade() -> None:
    op.drop_index("ix_domain_events_project_actor_recent", table_name="domain_events")
    op.drop_column("principals", "directory_affiliations")
