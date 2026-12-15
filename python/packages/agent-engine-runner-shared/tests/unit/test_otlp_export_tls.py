"""Tests for the OTLP exporter's TLS arguments (`setup._otlp_tls_kwargs`).

The project CA and the workload leaf belong to the project mTLS trust domain.
Only the platform's own OTLP intake — the host the platform stamps in
``OE_URL`` — may receive them: handing them to a tenant-declared https
collector would disclose the project's client identity and replace that
collector's trust store with the project CA. Every other https endpoint
exports with the stock exporter and the system trust store. On the intake,
an http URL or missing material must fail rather than send the project's
spans in plaintext or unauthenticated.
"""

import pytest

from agent_engine_runner_shared.tracing.setup import _otlp_tls_kwargs

INTAKE_HOST = "oe"
OE_URL = f"https://{INTAKE_HOST}:8443"
INTAKE_ENDPOINT = f"https://{INTAKE_HOST}:4319/v1/traces"
INTAKE_ENDPOINTS = [
    pytest.param(INTAKE_ENDPOINT, id="canonical"),
    pytest.param(f"HTTPS://{INTAKE_HOST}:4319/v1/traces", id="uppercase-scheme"),
]
PLAINTEXT_INTAKE_ENDPOINTS = [
    pytest.param(f"http://{INTAKE_HOST}:4319/v1/traces", id="canonical"),
    pytest.param(f"HTTP://{INTAKE_HOST}:4319/v1/traces", id="uppercase-scheme"),
]


def _write_tls_material(tmp_path) -> None:
    """Non-empty files: ``materialized_tls_paths`` refuses empty material."""
    for name in ("tls.crt", "tls.key", "ca.crt"):
        (tmp_path / name).write_bytes(b"-----BEGIN CERTIFICATE-----")


@pytest.fixture
def clear_otlp_and_tls_env(monkeypatch):
    """Clear the OTLP and TLS env for one test.

    Teardown drops what this file added to ``materialized_tls_paths``'s
    module-global temp-file cache, so other test files see the cache as it
    was.
    """
    for var in (
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "TLS_CERT_PATH",
        "TLS_KEY_PATH",
        "TLS_CA_CERT_PATH",
        "TLS_CERT_PEM",
        "TLS_KEY_PEM",
        "TLS_CA_CERT_PEM",
        "OE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    from agent_engine_runner_shared import tls_client

    yield
    tls_client._decoded_cert_paths.pop("TLS_CA_CERT_PEM", None)


def test_http_endpoint_outside_the_platform_intake_needs_no_tls_arguments(
    clear_otlp_and_tls_env, monkeypatch
):
    """An http endpoint that does not name the intake host — the local laptop
    path — carries no TLS arguments."""
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://otlp.example.com/v1/traces")
    assert _otlp_tls_kwargs() == {}


@pytest.mark.parametrize("endpoint", PLAINTEXT_INTAKE_ENDPOINTS)
def test_platform_intake_over_http_fails_closed(
    clear_otlp_and_tls_env, tmp_path, monkeypatch, endpoint
):
    """An http URL to the intake host must raise even with material mounted:
    the intake requires TLS, and plaintext export is not a fallback."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
    with pytest.raises(ValueError, match="refusing to export plaintext"):
        _otlp_tls_kwargs()


def test_https_endpoint_outside_the_platform_intake_gets_no_client_certificate(
    clear_otlp_and_tls_env, tmp_path, monkeypatch
):
    """A tenant-declared https collector must not receive the project leaf or
    have its trust store replaced by the project CA: it exports with the stock
    exporter and the system trust store."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://otlp.example.com/v1/traces")

    assert _otlp_tls_kwargs() == {}


def test_https_endpoint_without_oe_url_gets_no_client_certificate(
    clear_otlp_and_tls_env, tmp_path, monkeypatch
):
    """Without the platform's OE_URL stamp there is no proven intake host, so
    the material stays home instead of going to whatever host the endpoint
    names."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", INTAKE_ENDPOINT)

    assert _otlp_tls_kwargs() == {}


@pytest.mark.parametrize("oe_url", ["not-a-url", "http://[::1"])
def test_https_endpoint_with_unparseable_oe_url_gets_no_client_certificate(
    clear_otlp_and_tls_env, tmp_path, monkeypatch, oe_url
):
    """An OE_URL that yields no host cannot prove the intake, so the material
    stays home rather than following a best-effort match."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", oe_url)
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", INTAKE_ENDPOINT)

    assert _otlp_tls_kwargs() == {}


@pytest.mark.parametrize("endpoint", INTAKE_ENDPOINTS)
def test_platform_intake_without_material_fails_closed(
    clear_otlp_and_tls_env, monkeypatch, endpoint
):
    """The intake endpoint with no mounted material must raise: the exporter
    setup fails and degrades to the MongoDB trace store rather than sending
    the project's spans unauthenticated."""
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
    with pytest.raises(ValueError, match="refusing to export unauthenticated"):
        _otlp_tls_kwargs()


def test_platform_intake_error_masks_endpoint_credentials(clear_otlp_and_tls_env, monkeypatch):
    """The setup failure is logged with its traceback, so the endpoint in the
    message must not echo userinfo or a query-string API key."""
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "https://svc-user:svc-pass@oe:4319/v1/traces?api_key=sk-live-secret",
    )
    with pytest.raises(ValueError) as excinfo:
        _otlp_tls_kwargs()

    message = str(excinfo.value)
    assert "svc-user" not in message
    assert "svc-pass" not in message
    assert "sk-live-secret" not in message
    assert "https://<redacted>:<redacted>@oe:4319/v1/traces?api_key=<redacted>" in message


@pytest.mark.parametrize("endpoint", INTAKE_ENDPOINTS)
def test_platform_intake_with_material_presents_client_certificate(
    clear_otlp_and_tls_env, tmp_path, monkeypatch, endpoint
):
    """The intake host — same host as OE_URL, different port and path — gets
    the workload leaf and the project CA."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)

    assert _otlp_tls_kwargs() == {
        "certificate_file": str(tmp_path / "ca.crt"),
        "client_certificate_file": str(tmp_path / "tls.crt"),
        "client_key_file": str(tmp_path / "tls.key"),
    }


def test_platform_intake_match_ignores_endpoint_userinfo(
    clear_otlp_and_tls_env, tmp_path, monkeypatch
):
    """Userinfo is not part of the host: an endpoint that names the intake
    host with credentials in the URL is still the intake."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://svc:cred@oe:4319/v1/traces")

    assert _otlp_tls_kwargs() == {
        "certificate_file": str(tmp_path / "ca.crt"),
        "client_certificate_file": str(tmp_path / "tls.crt"),
        "client_key_file": str(tmp_path / "tls.key"),
    }


def test_platform_intake_host_match_is_case_insensitive(
    clear_otlp_and_tls_env, tmp_path, monkeypatch
):
    """Host names are case-insensitive, so an uppercase OE_URL host still
    matches the lowercase endpoint host."""
    _write_tls_material(tmp_path)
    monkeypatch.setenv("OE_URL", f"https://{INTAKE_HOST.upper()}:8443")
    monkeypatch.setenv("TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setenv("TLS_KEY_PATH", str(tmp_path / "tls.key"))
    monkeypatch.setenv("TLS_CA_CERT_PATH", str(tmp_path / "ca.crt"))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", INTAKE_ENDPOINT)

    assert _otlp_tls_kwargs() == {
        "certificate_file": str(tmp_path / "ca.crt"),
        "client_certificate_file": str(tmp_path / "tls.crt"),
        "client_key_file": str(tmp_path / "tls.key"),
    }


def test_platform_intake_with_pem_env_material_fails_closed_on_partial(
    clear_otlp_and_tls_env, monkeypatch
):
    """VM mode delivers the leaf as PEM env vars; a partial set must fail
    closed like a partial file mount.

    CA-only keeps the shared temp-file cache in tls_client untouched for
    CERT/KEY, whose cached paths other tests assert on.
    """
    monkeypatch.setenv("OE_URL", OE_URL)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", INTAKE_ENDPOINT)
    monkeypatch.setenv("TLS_CA_CERT_PEM", "-----BEGIN CERTIFICATE-----")
    with pytest.raises(RuntimeError, match="Partial TLS configuration"):
        _otlp_tls_kwargs()
