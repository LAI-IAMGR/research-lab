"""HTTPS session for the external services (Overpass, Open-Meteo)."""

import ssl

import requests
import truststore

USER_AGENT = "iamgr-research-lab"


class _TruststoreAdapter(requests.adapters.HTTPAdapter):
    """HTTPS with the operating system's certificate store: with the certifi bundle that requests ships, some
    Windows machines fail with CERTIFICATE_VERIFY_FAILED.

    Not truststore.inject_into_ssl(): it replaces ssl.SSLContext globally and, in some Python/truststore versions,
    recurses forever when called twice."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return super().init_poolmanager(*args, **kwargs)


def https_session() -> requests.Session:
    session = requests.Session()
    session.mount("https://", _TruststoreAdapter())
    session.headers["User-Agent"] = USER_AGENT
    return session
