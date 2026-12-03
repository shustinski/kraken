"""Index active image and vector versions by matrix position."""

from alembic import op

revision = "20261203_0013"
down_revision = "20261110_0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for axis in ("x", "y"):
        axes = (axis, "x") if axis == "y" else (axis,)
        coordinates = ", ".join(
            f"(substring((payload #> '{{parameters,{name}}}')::text from '^-?[0-9]{{1,18}}$')::bigint)" for name in axes
        )
        op.execute(
            f"CREATE INDEX ix_matrix_active_{axis} ON projections_current "
            f"(project_id, layer_id, {coordinates}) "
            "WHERE active IS TRUE"
        )


def downgrade() -> None:
    for axis in ("y", "x"):
        op.drop_index(f"ix_matrix_active_{axis}", table_name="projections_current")
