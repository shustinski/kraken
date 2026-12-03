"""Track changes to raster inputs per project and layer in the writing transaction."""

from alembic import op

revision = "20261203_0015"
down_revision = "20261203_0014"
branch_labels = None
depends_on = None


def _touch_function(name: str, transitions: tuple[str, ...]) -> None:
    # Transition tables let COPY and bulk updates advance each affected scope once.
    scopes = " UNION ".join(
        f"""SELECT project_id, COALESCE(layer_id,
                    CASE WHEN kind = 'layer' THEN entity_id ELSE project_id END) AS scope_id
            FROM {relation}
            WHERE kind IN ('project', 'layer', 'representation', 'artifact_series', 'artifact_version')"""
        for relation in transitions
    )
    op.execute(f"""
        CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            INSERT INTO matrix_raster_revisions (project_id, scope_id, revision)
            SELECT DISTINCT project_id, scope_id, 1 FROM ({scopes}) AS touched
            ORDER BY project_id, scope_id
            ON CONFLICT (project_id, scope_id) DO UPDATE
            SET revision = matrix_raster_revisions.revision + 1;
            RETURN NULL;
        END $$;
    """)


def upgrade() -> None:
    op.execute("""CREATE TABLE matrix_raster_revisions (
        project_id uuid NOT NULL, scope_id uuid NOT NULL, revision bigint NOT NULL,
        PRIMARY KEY (project_id, scope_id))""")
    _touch_function("matrix_touch_raster_scope", ("changed",))
    _touch_function("matrix_move_raster_scope", ("old_rows", "new_rows"))
    for operation, transition in (("INSERT", "NEW"), ("DELETE", "OLD")):
        op.execute(f"""CREATE TRIGGER matrix_raster_{operation.lower()} AFTER {operation} ON projections_current
            REFERENCING {transition} TABLE AS changed FOR EACH STATEMENT
            EXECUTE FUNCTION matrix_touch_raster_scope()""")
    op.execute("""CREATE TRIGGER matrix_raster_update AFTER UPDATE ON projections_current
        REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT
        EXECUTE FUNCTION matrix_move_raster_scope()""")


def downgrade() -> None:
    for operation in ("insert", "update", "delete"):
        op.execute(f"DROP TRIGGER matrix_raster_{operation} ON projections_current")
    op.execute("DROP FUNCTION matrix_move_raster_scope()")
    op.execute("DROP FUNCTION matrix_touch_raster_scope()")
    op.drop_table("matrix_raster_revisions")
