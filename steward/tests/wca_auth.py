"""Operator-plane access for tests.

The World Control API requires the host's operator token on every request. Tests act as the
operator and pass ``host.auth_token`` as the ``token`` query parameter, the same credential the
console login URL accepts.
"""

from __future__ import annotations

from urllib.parse import quote


def wca_url(host, path: str) -> str:
    """The host's WCA URL for ``path`` with the host's operator token attached."""
    base = f"{host.wca.url}{path}"
    return f"{base}{'&' if '?' in base else '?'}token={quote(host.auth_token, safe='')}"
