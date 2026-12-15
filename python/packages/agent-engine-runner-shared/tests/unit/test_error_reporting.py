import subprocess
import time

import pytest

import agent_engine_runner_shared.error_reporting as error_reporting
from agent_engine_runner_shared.error_reporting import (
    _before_send,
    _redact_value,
    redact_text,
    subprocess_output_tail,
    summarize_subprocess_failure,
)


def test_redact_text_scrubs_common_secret_patterns() -> None:
    home_dir = error_reporting._HOME_DIR or "/tmp/example-home"
    redacted = redact_text(
        f"token=abc123 password:shhh mongodb+srv://user:pass@example.mongodb.net/app {home_dir}/project"
    )

    assert "abc123" not in redacted
    assert "shhh" not in redacted
    assert "token=<redacted>" in redacted
    assert "password:<redacted>" in redacted
    assert "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app" in redacted
    assert home_dir not in redacted


def test_redact_text_masks_single_quoted_secrets() -> None:
    """Single-quoted keys/values are the Python-repr norm for error bodies —
    a double-quote-only separator lets them through to Sentry."""
    redacted = redact_text("{'api_key': 'sk-live-9', 'status': 400}")
    assert redacted == "{'api_key': '<redacted>', 'status': 400}"

    assert redact_text("password='hunter two spaces'") == "password='<redacted>'"
    assert redact_text("{'password':'p\\'w\\'d'}") == "{'password':'<redacted>'}"
    assert redact_text("{'token':42,'status':400}") == "{'token':<redacted>,'status':400}"
    assert redact_text("{'password':'my secret value") == "{'password':'<redacted>'"


def test_redact_text_masks_semicolon_and_comma_inside_bare_secrets() -> None:
    """A bare secret's ';' or ',' is inside the value, not a field boundary;
    a comma followed by a key-shaped token IS a boundary."""
    assert redact_text("password=part1;part2 rest") == "password=<redacted> rest"
    assert redact_text("secret=a,b;c,d done") == "secret=<redacted> done"
    assert (
        redact_text("token=abc,requestId=r1,status=400")
        == "token=<redacted>,requestId=r1,status=400"
    )


def test_redact_text_root_home_still_redacts_credentials() -> None:
    """HOME=/ (passwd-less container UID) must not destroy the credential
    patterns' "://" anchor — the degenerate home is skipped, not replaced."""
    original_home_dir = error_reporting._HOME_DIR
    error_reporting._HOME_DIR = "/"
    try:
        redacted = redact_text("connect failed: mongodb+srv://user:pass@example.mongodb.net/app")
        assert (
            redacted
            == "connect failed: mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app"
        )
        assert "pass" not in redacted
    finally:
        error_reporting._HOME_DIR = original_home_dir


def test_redact_text_degenerate_home_variants() -> None:
    original_home_dir = error_reporting._HOME_DIR
    try:
        for home in ["/", "//", "/..", "/."]:
            error_reporting._HOME_DIR = home
            redacted = redact_text("dsn mongodb://user:secret@host/db end")
            assert redacted == "dsn mongodb://<redacted>:<redacted>@host/db end", home
            assert "secret" not in redacted
    finally:
        error_reporting._HOME_DIR = original_home_dir


def test_redact_text_normal_home_still_scrubbed() -> None:
    original_home_dir = error_reporting._HOME_DIR
    error_reporting._HOME_DIR = "/home/testuser"
    try:
        assert (
            redact_text("/home/testuser/project/main.go failed") == "<home>/project/main.go failed"
        )
    finally:
        error_reporting._HOME_DIR = original_home_dir


def test_redact_value_masks_bare_secrets_under_secret_named_keys() -> None:
    """extra={"apiKey": "sk-..."} must never reach Sentry: a bare secret
    matches no inline text pattern, so the key name is the only signal."""
    redacted = _redact_value(
        {
            "apiKey": "sk-proj-abc123",
            "token": "ghp_secret",
            "nested": {"password": "hunter2", "note": "keep"},
            "normal": "hello",
            "count": 42,
        }
    )

    assert redacted["apiKey"] == "<redacted>"
    assert redacted["token"] == "<redacted>"
    assert redacted["nested"]["password"] == "<redacted>"
    assert redacted["nested"]["note"] == "keep"
    assert redacted["normal"] == "hello"
    assert redacted["count"] == 42


def test_redact_value_blocklist_is_case_insensitive_and_skips_empty() -> None:
    for key in ["apiKey", "API_KEY", "accessToken", "clientSecret", "Authorization"]:
        assert _redact_value("supersecret-value", key) == "<redacted>", key
    assert _redact_value("", "token") == ""
    assert _redact_value(42, "token") == 42


def test_redact_text_masks_quoted_secret_values_in_full() -> None:
    """A quoted secret containing spaces must be masked whole (escape-aware),
    not truncated at the first space — and the quotes stay so JSON parses."""
    redacted = redact_text('{"password": "hunter 2", "apiKey":"sk-live key", "note": "keep me"}')
    assert "hunter" not in redacted
    assert "sk-live" not in redacted
    assert '"password": "<redacted>"' in redacted
    assert '"apiKey":"<redacted>"' in redacted
    assert '"note": "keep me"' in redacted


def test_redact_text_masks_escaped_quote_inside_quoted_secret() -> None:
    redacted = redact_text('{"password": "hunt\\"er 2"}')
    assert "hunt" not in redacted
    assert redacted == '{"password": "<redacted>"}'


def test_redact_text_masks_at_bearing_passwords_on_any_scheme() -> None:
    """A password containing an unescaped '@' must be fully masked on generic
    schemes too — not just mongodb — without touching credential-free URLs."""
    redacted = redact_text("db1 postgres://user:p@ss@db.internal/prod; db2 redis://svc@ss@cache/0")
    assert "p@ss" not in redacted
    assert "svc@ss" not in redacted
    assert "postgres://<redacted>:<redacted>@db.internal/prod" in redacted
    assert "redis://<redacted>:<redacted>@cache/0" in redacted


def test_redact_text_preserves_credential_free_urls_and_prose() -> None:
    """A plain URL followed by prose containing an '@' (an email, a second
    URI) must survive intact — a scheme-bounded greedy run would otherwise
    collapse the host, path, and intervening diagnostic text."""
    text = "GET https://api.example.com/v1/users failed with 503; contact ops@corp.com for help"
    assert redact_text(text) == text


def test_redact_text_fails_closed_when_userinfo_sits_behind_a_slash() -> None:
    """An unescaped '/' in the password ends _URL_USERINFO_PATTERN's run at
    the authority's first '/', so the '@' and the credentials before it sit
    in what a URL parser then reads as the path (urlsplit reports no
    userinfo and would echo the raw value back). The redactor must fail
    closed to a placeholder rather than return the URL unchanged."""
    for text in (
        "https://user:123/secret@oe:4319/v1/traces",
        'export failed for "https://user:123/secret@oe:4319/v1/traces"',
    ):
        redacted = redact_text(text)
        assert "user" not in redacted
        assert "123" not in redacted
        assert "secret" not in redacted
        assert "<redacted-url>" in redacted, text


def test_redact_text_fails_closed_when_slash_ends_password_before_at_sign() -> None:
    """A password that ends at the '/' leaves the '@' at the start of the
    path. The text before that '/' is not a port, so the token is masked."""
    for text in (
        "https://user:pass/@host",
        'export failed for "https://user:pa/ss/@host/v1/traces"',
    ):
        redacted = redact_text(text)
        assert "user" not in redacted, text
        assert "pass" not in redacted, text
        assert "pa/ss" not in redacted, text
        assert "<redacted-url>" in redacted, text


def test_redact_text_masks_only_userinfo_when_scoped_path_follows_real_userinfo() -> None:
    assert (
        redact_text("GET https://u:p@registry.npmjs.org/@types/node")
        == "GET https://<redacted>:<redacted>@registry.npmjs.org/@types/node"
    )


def test_redact_text_masks_whole_credential_shaped_at_sign_after_numeric_port_path() -> None:
    """A URL with a port cannot be told by shape from userinfo behind a '/', so
    an '@' after a non-'/' character in its path masks the token whole."""
    assert (
        redact_text("fetch https://host:8443/files/report@2x.png failed")
        == "fetch <redacted-url> failed"
    )


def test_redact_text_preserves_urls_with_at_leading_path_segments() -> None:
    """An '@' that starts a path segment is not userinfo, so a scoped npm path
    and a user-profile path must survive the fail-closed net unchanged."""
    for text in (
        "GET https://registry.npmjs.org/@types/node failed",
        "see https://host/@user/profile",
        "see https://host:8443/@user/profile",
    ):
        assert redact_text(text) == text, text


def test_redact_text_still_redacts_normal_endpoint_userinfo() -> None:
    """A well-formed endpoint keeps its host and path — only the userinfo is
    masked — through the same shared redactor the OTLP error site uses."""
    assert (
        redact_text("https://user:pass@oe:4319/v1/traces")
        == "https://<redacted>:<redacted>@oe:4319/v1/traces"
    )


def test_redact_text_mongo_credential_in_json_body_preserves_siblings() -> None:
    """A mongodb credential echoed inside a compact JSON body must be masked
    without folding later siblings (an email in the next field) into it."""
    redacted = redact_text('{"error":"mongodb://u:p@h1/db","email":"a@b.com"}')
    assert redacted == '{"error":"mongodb://<redacted>:<redacted>@h1/db","email":"a@b.com"}'


def test_redact_text_masks_uri_userinfo_with_special_char_passwords() -> None:
    """Passwords carrying an unescaped '@' or whitespace defeated the old
    first-'@' pattern and leaked into Sentry events."""
    redacted = redact_text(
        "err mongodb+srv://user@ssword@example.mongodb.net/app; "
        "err2 mongodb://user:pass word@host/db; "
        "err3 mongodb://user:pass\nword@host/db; "
        "pair mongodb://u:p@h1/db and mongodb://u2:p2@h2/db2"
    )

    assert "ssword" not in redacted
    assert "pass word" not in redacted
    assert "pass\nword" not in redacted
    assert "u:p" not in redacted
    assert "u2:p2" not in redacted
    assert "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app" in redacted
    assert redacted.count("mongodb://<redacted>:<redacted>@host/db") == 2
    assert "mongodb://<redacted>:<redacted>@h1/db" in redacted
    assert "mongodb://<redacted>:<redacted>@h2/db2" in redacted


def test_redact_text_masks_every_at_sign_in_a_password() -> None:
    assert (
        redact_text("https://user:pass@word@host/path") == "https://<redacted>:<redacted>@host/path"
    )


def test_redact_text_masks_userinfo_with_an_empty_username() -> None:
    assert redact_text("redis://:pw@cache:6379/0") == "redis://<redacted>:<redacted>@cache:6379/0"
    assert redact_text("https://:pass@host/x") == "https://<redacted>:<redacted>@host/x"


def test_redact_text_masks_userinfo_whose_user_name_carries_an_at_sign() -> None:
    """A user name carrying an '@' (git credentials of the form
    user@example.com:token@host) must not stop the userinfo run before the
    password. A port-path token and an empty password keep their text."""
    assert (
        redact_text("https://john@example.com:s3cret@git.example.com/repo.git")
        == "https://<redacted>:<redacted>@git.example.com/repo.git"
    )
    assert redact_text("https://user:@host") == "https://<redacted>:<redacted>@host"
    assert redact_text("https://host:8443/@user/profile") == "https://host:8443/@user/profile"


def test_redact_text_masks_embedded_userinfo_behind_a_port_path() -> None:
    """The port-path token keeps its tail unscanned, so a nested URL's
    userinfo must mask the whole token."""
    assert redact_text("https://proxy:8443/@x?next=https://user:pass/@host") == "<redacted-url>"


def test_redact_text_keeps_port_path_token_whose_nested_url_has_no_userinfo() -> None:
    text = "GET https://proxy:8443/@x?next=https://example.com/a failed"
    assert redact_text(text) == text


def test_redact_text_stays_linear_on_dot_joined_scheme_run() -> None:
    text = "scheme://" + "a." * 32_000
    started = time.perf_counter()
    assert redact_text(text) == text
    assert time.perf_counter() - started < 1.0


def test_redact_text_stays_linear_on_nested_port_path_tokens() -> None:
    started = time.perf_counter()
    assert redact_text("https://a:1/@" * 5_000) == "<redacted-url>"
    assert time.perf_counter() - started < 1.0


def test_summarize_subprocess_failure_prefers_meaningful_output_line() -> None:
    exc = subprocess.CalledProcessError(
        1,
        ["uv", "sync", "--no-dev"],
        output=(
            "Resolved 12 packages\n"
            "  × No solution found when resolving dependencies:\n"
            "  ╰─▶ Because missing-package was not found in the package registry\n"
        ),
    )

    assert (
        summarize_subprocess_failure(exc)
        == "uv sync failed: Because missing-package was not found in the package registry"
    )


def test_subprocess_output_tail_keeps_recent_output() -> None:
    exc = subprocess.CalledProcessError(
        1,
        ["uv", "pip", "install"],
        output="first line\nsecond line\nthird line",
    )

    assert subprocess_output_tail(exc) == "first line\nsecond line\nthird line"


def test_before_send_redacts_exception_values() -> None:
    event = {
        "request": {
            "url": "https://user:pass@example.com/path?token=abc123",
            "headers": {"Authorization": "Bearer abc.def"},
        },
        "user": {"email": "mongodb+srv://user:pass@example.mongodb.net/app"},
        "tags": {"dsn": "mongodb+srv://user:pass@example.mongodb.net/app"},
        "modules": {"pkg": "/tmp/home/project"},
        "exception": {
            "values": [
                {
                    "value": "token=abc123 at /tmp/home/project",
                    "stacktrace": {
                        "frames": [
                            {
                                "filename": "/tmp/home/project/app.py",
                                "vars": {"Authorization": "Bearer abc.def"},
                            }
                        ]
                    },
                }
            ]
        },
    }

    error_reporting._HOME_DIR = "/tmp/home"
    redacted = _before_send(event, {})

    value = redacted["exception"]["values"][0]["value"]
    frame = redacted["exception"]["values"][0]["stacktrace"]["frames"][0]
    assert (
        redacted["request"]["url"]
        == "https://<redacted>:<redacted>@example.com/path?token=<redacted>"
    )
    # The Authorization key matches the secret-key blocklist, so the whole
    # header value is masked (stricter than the bearer-regex scheme-prefix
    # form, and consistent with the Go redactor's credential-header rule).
    assert redacted["request"]["headers"]["Authorization"] == "<redacted>"
    assert (
        redacted["user"]["email"] == "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app"
    )
    assert redacted["tags"]["dsn"] == "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app"
    assert redacted["modules"]["pkg"] == "<home>/project"
    assert "abc123" not in value
    assert "<home>" in value
    assert frame["filename"] == "<home>/project/app.py"
    assert frame["vars"]["Authorization"] == "<redacted>"


def test_redact_text_tolerates_missing_home_dir() -> None:
    original_home_dir = error_reporting._HOME_DIR
    error_reporting._HOME_DIR = ""
    try:
        redacted = redact_text("token=abc123 /tmp/project")
    finally:
        error_reporting._HOME_DIR = original_home_dir

    assert redacted == "token=<redacted> /tmp/project"


# Built by concatenation so secret scanners do not flag the fixtures.
_PEM_BEGIN = "-----BEGIN " + "RSA PRIVATE KEY-----"
_PEM_END = "-----END " + "RSA PRIVATE KEY-----"
_OPENAI_KEY = "sk-" + "proj_Ab3dEf6hIj9kLm2nOp5q"
_ATLAS_SECRET = "mdb_sa_sk_" + "Zx9-Yw8_Vu7Ts6Rq5"


def test_redact_text_masks_pem_private_key_and_keeps_context() -> None:
    redacted = redact_text(
        f"load failed for host db.example.net: {_PEM_BEGIN}\nMIIEow\nIBAAKC\n{_PEM_END} (bad padding)"
    )

    assert redacted == "load failed for host db.example.net: <redacted> (bad padding)"


@pytest.mark.parametrize("label", ["", "RSA ", "EC ", "OPENSSH ", "ENCRYPTED ", "DSA "])
def test_redact_text_masks_every_pem_private_key_label(label: str) -> None:
    block = f"-----BEGIN {label}PRIVATE KEY-----\nAAAA\n-----END {label}PRIVATE KEY-----"

    assert redact_text(f"a {block} b {block} c") == "a <redacted> b <redacted> c"


def test_redact_text_masks_block_after_unmatched_header_of_another_label() -> None:
    # Any label's footer closes a block, so a stray generic header cannot end
    # the scan before a complete RSA block.
    stray = "-----BEGIN " + "PRIVATE KEY-----"
    text = f"a {stray} b {_PEM_BEGIN}\nMIIEow\n{_PEM_END} c"

    redacted = redact_text(text)

    assert "MIIEow" not in redacted
    assert redacted == "a <redacted> c"


def test_redact_text_credential_free_url_tokens_stay_linear() -> None:
    """A colon-heavy authority and a run of back-to-back scheme starts, none
    carrying an '@', are credential-free text. Redaction must return them
    unchanged without rescanning each token's tail."""
    import time

    for text in ("x://" + ":" * 20_000 + "/" + "a" * 20_000, "a://:/" * 20_000):
        started = time.monotonic()
        redacted = redact_text(text)

        assert time.monotonic() - started < 1.0
        assert redacted == text


def test_redact_text_unmatched_pem_headers_stay_linear() -> None:
    import time

    text = _PEM_BEGIN * 10_000
    started = time.monotonic()
    redacted = redact_text(text)

    assert time.monotonic() - started < 1.0
    assert redacted == text


def test_redact_text_masks_openai_style_key_and_keeps_context() -> None:
    redacted = redact_text(f"Incorrect API key provided: {_OPENAI_KEY} for api.openai.com")

    assert _OPENAI_KEY not in redacted
    assert redacted == "Incorrect API key provided: sk-<redacted> for api.openai.com"


def test_redact_text_keeps_short_sk_prefixed_words() -> None:
    assert redact_text("sk-learn is installed; task-sk-12") == "sk-learn is installed; task-sk-12"


def test_redact_text_masks_atlas_service_account_secret() -> None:
    redacted = redact_text(f"auth with {_ATLAS_SECRET} rejected by cloud.mongodb.com")

    assert redacted == "auth with mdb_sa_sk_<redacted> rejected by cloud.mongodb.com"


def test_redact_text_masks_mongodb_driver_uri_userinfo_and_keeps_host() -> None:
    redacted = redact_text(
        "ServerSelectionTimeoutError: mongodb+srv://app:Pa55w0rd@cluster0.abcde.mongodb.net/?retryWrites=true"
        " timed out"
    )

    assert "Pa55w0rd" not in redacted
    assert "cluster0.abcde.mongodb.net" in redacted
    assert redacted.startswith("ServerSelectionTimeoutError: mongodb+srv://<redacted>:<redacted>@")


def test_redact_text_leaves_benign_driver_error_unchanged() -> None:
    text = "OperationFailure: Cannot do exclusion on field a in inclusion projection; mixed inclusion and exclusion projection"

    assert redact_text(text) == text
