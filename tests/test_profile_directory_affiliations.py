from dataclasses import replace

import pytest

from kraken_manager.infrastructure.auth.ldap import Ldap3Transport, LdapClient
from tests.ldap_fixtures import FakeLdap, _ldap_identity, make_broker

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_ldap3_reads_department_and_all_direct_groups():
    ldap3 = pytest.importorskip("ldap3")
    connection = ldap3.Connection(ldap3.Server("test"), client_strategy=ldap3.MOCK_SYNC)
    connection.bind()
    dn = "cn=Ivan,dc=test"
    connection.strategy.add_entry(
        dn,
        {
            "objectClass": ["person"],
            "cn": "Ivan",
            "displayName": "Ivan Petrov",
            "department": "Металлография",
            "memberOf": ["CN=Design,OU=Groups,DC=test", "CN=Review,OU=Groups,DC=test"],
        },
    )
    transport = object.__new__(Ldap3Transport)
    transport.base_dn = "dc=test"
    transport._connection = connection
    user_dn, attrs = transport.search_user("(cn=Ivan)")
    assert user_dn == dn
    user = LdapClient._identity("ivan", attrs)
    assert user.display_name == "Ivan Petrov"
    assert user.department == "Металлография"
    assert user.groups == ("Design", "Review")


def test_login_refreshes_private_affiliations_without_granting_permissions(database):
    services, accounts, _, _ = database
    identity = _ldap_identity("profile-user")
    fake = FakeLdap({"profile-user": replace(identity, department="ОТК", groups=("Review",))})
    broker = make_broker(accounts, services.identities, fake, None)
    assert broker.authenticate("profile-user", "test")
    principal = services.identities.find_by_login("profile-user")
    assert services.identities.directory_affiliations(principal.id) == ("ОТК", ("Review",))
    services.identities.save(principal)
    assert services.identities.directory_affiliations(principal.id) == ("ОТК", ("Review",))
    fake.identities["profile-user"] = identity
    assert broker.authenticate("profile-user", "test")
    assert services.identities.directory_affiliations(principal.id) == (None, ())
    assert services.identities.get(principal.id).system_roles == principal.system_roles
