"""Transport policy for configured departmental HTTP endpoints."""

import socket
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from urllib.parse import ParseResult, urlsplit

_PRIVATE_NETWORKS = tuple(ip_network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def _local_address(address: IPv4Address | IPv6Address) -> bool:
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback or address.is_link_local or any(address in network for network in _PRIVATE_NETWORKS)


def server_host(url: str) -> str:
    """Return the ``host[:port]`` of a server URL for display by inner layers."""
    address = urlsplit(url)
    host = address.hostname or ""
    if address.port:
        host += f":{address.port}"
    return host


def validate_http_network(url: ParseResult) -> None:
    if url.scheme != "http":
        return
    host = url.hostname
    if not host:
        raise ValueError("Укажите адрес сервера.")
    try:
        addresses = [ip_address(host)]
    except ValueError:
        try:
            records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except socket.gaierror:
            # The host cannot be resolved, so we cannot prove it is a local address. HTTP is only
            # allowed for local endpoints; fail closed and require HTTPS rather than reporting a
            # bare DNS error (a reserved/unreachable name is treated as non-local).
            raise ValueError(
                "HTTP доступен для локальных адресов. Для публичного адреса требуется HTTPS."
            ) from None
        addresses = [ip_address(record[4][0]) for record in records]
    if not addresses or not all(_local_address(address) for address in addresses):
        raise ValueError("HTTP доступен для локальных адресов. Для публичного адреса требуется HTTPS.")
