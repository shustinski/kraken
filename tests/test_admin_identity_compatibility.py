"""Core account reads must work while a workstation is awaiting migration 0017."""

from uuid import uuid4

import sqlalchemy as sa

from kraken_manager.domain.identity import Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.postgres.identity_store import PostgresIdentityAclStore


def test_admin_project_members_before_directory_affiliations_migration():
    engine = sa.create_engine("sqlite://")
    store = PostgresIdentityAclStore(engine, create_schema_for_tests=True)
    person = Principal.local(subject="owner", login="owner", display_name="Owner")
    project = str(uuid4())
    store.save(person)
    store.assign(
        ProjectRoleAssignment.create(
            project_id=project,
            principal_id=person.id,
            role=ProjectRole.MAINTAINER,
            assigned_by=person.id,
        )
    )
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE principals DROP COLUMN directory_affiliations")
    assert store.list_for_project(project, include_inactive=True) == (person,)
    assert store.list() == (person,)
    assert (
        store.get(person.id) == store.get_by_external_key(person.external_key) == store.find_by_login("owner") == person
    )
