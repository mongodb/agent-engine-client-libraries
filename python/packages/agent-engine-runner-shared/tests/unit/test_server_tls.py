"""Tests for the inbound runner listener's mutual TLS serving mode.

The serving stamp is authoritative: a stamped boot serves mutual TLS and fails
without complete material, whatever other marker it carries. An unstamped boot
serves plaintext only as a oneshot workload (the operator's
``AGENTIC_WORKLOAD_ONESHOT`` marker) or behind the local-development marker
with no TLS variable set. Every other boot fails. A stamped listener rejects a
peer that presents no certificate.
"""

from __future__ import annotations

import asyncio
import os
import socket
import ssl
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import uvicorn

from agent_engine_runner_shared.server.base import BaseServer, _serving_ssl_arguments
from agent_engine_runner_shared.startup_state import reset_startup_state

_TLS_ENV_VARS = (
    "TLS_CERT_PATH",
    "TLS_KEY_PATH",
    "TLS_CA_CERT_PATH",
    "TLS_CERT_PEM",
    "TLS_KEY_PEM",
    "TLS_CA_CERT_PEM",
    "AGENTIC_WORKLOAD_MTLS_SERVING",
    "AGENTIC_WORKLOAD_ONESHOT",
    "AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING",
)


@pytest.fixture
def clear_tls_env():
    saved = {k: os.environ.get(k) for k in _TLS_ENV_VARS}
    for k in _TLS_ENV_VARS:
        os.environ.pop(k, None)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture
def mounted_material(tmp_path, clear_tls_env):
    """Write a CA and a leaf like the operator's CSI mount and point the
    TLS_*_PATH env vars at them."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    def write(name, cert, key=None):
        cert_path = tmp_path / f"{name}.crt"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        if key is not None:
            key_path = tmp_path / f"{name}.key"
            key_path.write_bytes(
                key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            )
            return str(cert_path), str(key_path)
        return str(cert_path), None

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-project-ca")])
    now = x509_certificate_time()
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now[0])
        .not_valid_after(now[1])
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, _ = write("ca", ca_cert)

    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "aer.test")]))
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now[0])
        .not_valid_after(now[1])
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("aer.p.mdbap.internal")]),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage(
                [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH, x509.oid.ExtendedKeyUsageOID.CLIENT_AUTH]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    cert_path, key_path = write("tls", leaf_cert, leaf_key)

    os.environ["TLS_CERT_PATH"] = cert_path
    os.environ["TLS_KEY_PATH"] = key_path
    os.environ["TLS_CA_CERT_PATH"] = ca_path
    # The deployed shape: the OE stamps the boot for mutual TLS serving when
    # it delivers the leaf.
    os.environ["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1"
    yield tmp_path


def x509_certificate_time():
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    return now - timedelta(days=1), now + timedelta(days=30)


_STAMP = "AGENTIC_WORKLOAD_MTLS_SERVING"
_DEV_MARKER = "AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"

# Both markers that make a boot read the mounted TLS material.
_MATERIAL_REQUIRING_MARKERS = pytest.mark.parametrize("marker", [_STAMP, _DEV_MARKER])


def _assert_refuses_plaintext_naming_both_markers():
    with pytest.raises(RuntimeError) as excinfo:
        _serving_ssl_arguments()
    message = str(excinfo.value)
    assert _STAMP in message
    assert _DEV_MARKER in message
    assert "Upgrade the project's Orchestration Engine" in message
    assert "agentengine dev up" in message


class TestServingSSLArguments:
    def test_oneshot_marker_serves_plaintext_without_stamp(self, clear_tls_env):
        """The operator's oneshot marker serves plaintext: no stamp and no
        material are mounted on a oneshot guest, and the kubelet probes the
        port over HTTP."""
        os.environ["AGENTIC_WORKLOAD_ONESHOT"] = "1"
        assert _serving_ssl_arguments() == {}

    def test_stamped_boot_with_oneshot_marker_still_serves_mutual_tls(self, mounted_material):
        """A forged or inherited oneshot marker must not downgrade a stamped boot."""
        os.environ["AGENTIC_WORKLOAD_ONESHOT"] = "1"
        assert _serving_ssl_arguments()["ssl_cert_reqs"] == ssl.CERT_REQUIRED

    def test_stamped_boot_with_oneshot_marker_and_no_material_fails_closed(self, clear_tls_env):
        """A stamped oneshot boot with nothing mounted must raise instead of
        binding plaintext."""
        os.environ["AGENTIC_WORKLOAD_ONESHOT"] = "1"
        os.environ[_STAMP] = "1"
        with pytest.raises(RuntimeError, match="no TLS material is mounted"):
            _serving_ssl_arguments()

    def test_stamped_boot_with_dev_marker_still_serves_mutual_tls(self, mounted_material):
        """The dev marker must not downgrade a stamped boot."""
        os.environ[_DEV_MARKER] = "1"
        assert _serving_ssl_arguments()["ssl_cert_reqs"] == ssl.CERT_REQUIRED

    def test_stamped_boot_with_dev_marker_and_no_material_fails_closed(self, clear_tls_env):
        os.environ[_DEV_MARKER] = "1"
        os.environ[_STAMP] = "1"
        with pytest.raises(RuntimeError, match="no TLS material is mounted"):
            _serving_ssl_arguments()

    def test_boot_without_stamp_or_marker_fails_closed_naming_both_markers(self, clear_tls_env):
        """No stamp and no dev marker means no plaintext fallback."""
        _assert_refuses_plaintext_naming_both_markers()

    def test_dev_marker_serves_plaintext_when_no_tls_variable_is_set(self, clear_tls_env):
        os.environ[_DEV_MARKER] = "1"
        assert _serving_ssl_arguments() == {}

    def test_dev_marker_value_other_than_one_fails_closed(self, clear_tls_env):
        os.environ[_DEV_MARKER] = "true"
        _assert_refuses_plaintext_naming_both_markers()

    def test_dev_marker_with_full_mount_serves_mutual_tls(self, mounted_material):
        """A dev stack that does mount an identity gets mutual TLS."""
        os.environ.pop(_STAMP, None)
        os.environ[_DEV_MARKER] = "1"
        assert _serving_ssl_arguments()["ssl_cert_reqs"] == ssl.CERT_REQUIRED

    def test_partial_mount_without_stamp_or_marker_fails_closed(self, clear_tls_env):
        """A partial mount must not read as "no TLS at all": a boot with
        neither marker over it raises instead of serving plaintext."""
        os.environ["TLS_CERT_PATH"] = "/tmp/tls.crt"
        _assert_refuses_plaintext_naming_both_markers()

    @_MATERIAL_REQUIRING_MARKERS
    def test_partial_mount_fails_closed(self, clear_tls_env, marker):
        """A boot that reads the mount must raise rather than serve with an
        incomplete identity."""
        os.environ["TLS_CERT_PATH"] = "/tmp/tls.crt"
        os.environ[marker] = "1"
        with pytest.raises(RuntimeError, match="Partial TLS configuration"):
            _serving_ssl_arguments()

    @_MATERIAL_REQUIRING_MARKERS
    def test_empty_mount_files_fail_closed(self, clear_tls_env, tmp_path, marker):
        """A configured mount whose files are empty is broken material, not
        "no TLS at all": the boot must fail instead of serving plaintext."""
        for name in ("tls.crt", "tls.key", "ca.crt"):
            (tmp_path / name).write_bytes(b"")
        os.environ["TLS_CERT_PATH"] = str(tmp_path / "tls.crt")
        os.environ["TLS_KEY_PATH"] = str(tmp_path / "tls.key")
        os.environ["TLS_CA_CERT_PATH"] = str(tmp_path / "ca.crt")
        os.environ[marker] = "1"
        with pytest.raises(RuntimeError, match="is empty"):
            _serving_ssl_arguments()

    @_MATERIAL_REQUIRING_MARKERS
    def test_missing_mount_file_fails_closed(self, clear_tls_env, tmp_path, marker):
        """A configured mount missing a file must fail the boot instead of
        reading as "no TLS at all" and serving plaintext."""
        (tmp_path / "tls.crt").write_bytes(b"-----BEGIN CERTIFICATE-----")
        (tmp_path / "ca.crt").write_bytes(b"-----BEGIN CERTIFICATE-----")
        os.environ["TLS_CERT_PATH"] = str(tmp_path / "tls.crt")
        os.environ["TLS_KEY_PATH"] = str(tmp_path / "tls.key")
        os.environ["TLS_CA_CERT_PATH"] = str(tmp_path / "ca.crt")
        os.environ[marker] = "1"
        with pytest.raises(RuntimeError, match="private key"):
            _serving_ssl_arguments()

    def test_full_mount_requires_client_certificates(self, mounted_material):
        """With material mounted, uvicorn must present the component leaf and
        require a client certificate verified against the project CA."""
        kwargs = _serving_ssl_arguments()
        assert kwargs["ssl_certfile"] == str(mounted_material / "tls.crt")
        assert kwargs["ssl_keyfile"] == str(mounted_material / "tls.key")
        assert kwargs["ssl_ca_certs"] == str(mounted_material / "ca.crt")
        assert kwargs["ssl_cert_reqs"] == ssl.CERT_REQUIRED

    def test_full_mount_without_stamp_or_marker_fails_closed(self, mounted_material):
        """Mounted material serves only under the stamp or the dev marker: a
        boot with neither raises instead of serving plaintext."""
        os.environ.pop(_STAMP, None)
        _assert_refuses_plaintext_naming_both_markers()

    def test_serving_stamp_without_material_fails_closed(self, clear_tls_env):
        """A stamp with no material to serve under must fail the boot rather
        than silently serving plaintext when the OE expects mutual TLS."""
        os.environ[_STAMP] = "1"
        with pytest.raises(RuntimeError, match="no TLS material is mounted"):
            _serving_ssl_arguments()


def _free_tcp_port():
    """Bind an ephemeral port so ``run`` gets a concrete port number.

    ``BaseServer.run`` treats ``port=0`` as unset and falls back to the mode
    default, so a listener on an arbitrary port has to be picked here.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(port, mounted_material, with_client_cert):
    """GET /healthz over TLS. Returns the response status, or None when
    the connection died — in TLS 1.3 the client-side handshake can
    complete before the server has judged the client certificate, so the
    rejection of a certificate-less peer surfaces on the first request."""
    import http.client

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(str(mounted_material / "ca.crt"))
    if with_client_cert:
        ctx.load_cert_chain(
            str(mounted_material / "tls.crt"),
            str(mounted_material / "tls.key"),
        )
    raw = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        conn = ctx.wrap_socket(raw, server_hostname="aer.p.mdbap.internal")
        try:
            http_conn = http.client.HTTPConnection("127.0.0.1", port)
            http_conn.sock = conn
            http_conn.request("GET", "/healthz")
            response = http_conn.getresponse()
            response.read()
            return response.status
        finally:
            conn.close()
    except OSError:
        # A TLS alert or connection reset is the server refusing the peer.
        return None
    finally:
        raw.close()


class _ServingTestServer(BaseServer):
    """A runner server with a health route, for tests that start it for real."""

    def __init__(self) -> None:
        super().__init__(SimpleNamespace(app_name="tls-test"))

    @property
    def mode_name(self) -> str:
        return "tool"

    def register_routes(self, app) -> None:
        @app.get("/healthz")
        async def healthz():
            return {"status": "ok"}


class TestServingTLSHandshake:
    """Real handshakes against the uvicorn listener built from the arguments
    the server hands to uvicorn."""

    @staticmethod
    def _start_server(ssl_kwargs):
        app = _minimal_app()

        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            **ssl_kwargs,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 15
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not server.started:
            raise RuntimeError("uvicorn did not start")
        return server

    def test_peer_without_certificate_is_rejected(self, mounted_material):
        """A peer presenting no certificate gets no HTTP answer at all: the
        server demands a client certificate chaining to the project CA, so
        any status, not just 2xx, would mean the peer got past TLS."""
        server = self._start_server(_serving_ssl_arguments())
        try:
            port = server.servers[0].sockets[0].getsockname()[1]
            status = _request(port, mounted_material, with_client_cert=False)
            assert status is None, (
                f"listener answered a peer that presented no client certificate (status {status})"
            )
        finally:
            server.should_exit = True

    def test_peer_with_project_certificate_is_accepted(self, mounted_material):
        """A peer presenting the project-CA leaf gets served: the handshake
        completes and /healthz answers 200 over TLS."""
        server = self._start_server(_serving_ssl_arguments())
        try:
            port = server.servers[0].sockets[0].getsockname()[1]
            status = _request(port, mounted_material, with_client_cert=True)
            assert status == 200
        finally:
            server.should_exit = True


class TestRunServingTLS:
    """A listener started through ``BaseServer.run`` serves mutual TLS.

    The handshakes above build their own ``uvicorn.Config``, so they pass even
    if ``run`` stops handing the serving arguments to uvicorn. This test
    drives the listener ``run`` actually builds on the port it binds.
    """

    def test_run_serves_mutual_tls_on_the_workload_port(self, mounted_material, monkeypatch):
        instances: list[Any] = []

        class _RecordingServer(uvicorn.Server):
            def __init__(self, config):
                super().__init__(config)
                instances.append(self)

        monkeypatch.setattr(uvicorn, "Server", _RecordingServer)

        server = _ServingTestServer()
        port = _free_tcp_port()
        errors: list[BaseException] = []

        def _serve():
            try:
                asyncio.run(server.run(host="127.0.0.1", port=port))
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15

            def _wait_until(predicate) -> None:
                while not predicate():
                    if errors:
                        raise errors[0]
                    if time.monotonic() > deadline:
                        raise RuntimeError("timed out waiting for the listener")
                    time.sleep(0.05)

            _wait_until(lambda: bool(instances))
            listener = instances[0]
            _wait_until(lambda: listener.started)

            assert _request(port, mounted_material, with_client_cert=False) is None
            assert _request(port, mounted_material, with_client_cert=True) == 200
        finally:
            if instances:
                instances[0].should_exit = True
            thread.join(timeout=10)
            # run() marks startup complete through the listener; do not leak
            # that process-global flag into the launcher tests.
            reset_startup_state()


def _minimal_app():
    """A FastAPI app standing in for a runner server under test."""
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app
