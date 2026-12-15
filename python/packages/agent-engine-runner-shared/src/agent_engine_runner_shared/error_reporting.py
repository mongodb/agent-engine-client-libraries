"""Shared local error reporting helpers for CLI-generated runtime flows."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import sentry_sdk
    from sentry_sdk._types import LogLevelStr
    from sentry_sdk.types import Event, Hint
else:
    try:
        import sentry_sdk
        from sentry_sdk.types import Event, Hint
    except ImportError:
        sentry_sdk = None  # type: ignore[assignment]
        Event = dict[str, Any]  # type: ignore[misc,assignment]
        Hint = dict[str, Any]  # type: ignore[misc,assignment]
    LogLevelStr = str

_ENABLED = False
_MAX_SUMMARY_LINE_LENGTH = 240
_MAX_OUTPUT_TAIL_CHARS = 8 * 1024
# Inline keyword=value / keyword: value. The separator tolerates the key's
# closing quote in EITHER style and whitespace on either side ("token": "v",
# 'token': 'v', token = v) — single-quoted shapes are the Python-repr /
# JS-dump norm for error bodies, and a double-quote-only separator lets them
# through. The value is an escape-aware quoted string in either quote style,
# the same quoted run UNTERMINATED at end of input (length-capped messages),
# or a bare run extending through ';' and through ',' inside an opaque secret
# (password=part1;part2 must not leak its suffix) but stopping at a ',' that
# begins another field — the lookahead treats a following key= / key: token
# as a field boundary, so token=abc,requestId=r1 keeps its siblings readable.
# Same contract as the local-dev-ui scrubbers.
_SECRET_INLINE_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password)"
    r"([\"']?\s*[=:]\s*)"
    r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*$|'(?:\\.|[^'\\])*$|[^\s,]+(?:,(?!\s*[\"']?[A-Za-z0-9_.\-]+[\"']?\s*[=:])[^\s,]+)*)"
)
_BEARER_PATTERN = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-+/=~]+")
# Key-name blocklist for structured payloads: a bare secret under a
# secret-named field matches no inline content pattern, so the field name
# itself must trigger masking.
_SECRET_KEY_PATTERN = re.compile(
    r"^(api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|token|secret|password|credential|authorization|private[_-]?key|client[_-]?secret)$",
    re.IGNORECASE,
)
# Same GREEDY-to-last-'@' semantics as agent_engine_runner_shared.tracing.scrub_credentials

# Generalized to any scheme: the old pattern stopped at the
# first '@' and could not cross whitespace, leaking the password tail of URIs
# whose password carried an unescaped '@' or space into Sentry events. The
# tempered run never crosses a second URL's scheme and may over-redact text
# after the URL that carries its own '@' — fail-closed on purpose.
# Userinfo on any scheme, greedy to the LAST '@' before '/' or whitespace —
# so passwords containing an unescaped '@' are fully masked on every scheme,
# while credential-free URLs followed by prose (an email, a second URI) are
# never touched: the run cannot cross '/' or whitespace, so it stops at the
# authority boundary. Passwords containing a space, newline, or '/' on
# non-mongodb schemes remain uncovered — that shape is indistinguishable
# from prose around a plain URL, and mongodb(+srv) is fully covered by the
# greedy pattern below.
# The optional group skips a scheme run without userinfo, so the scan stays linear.
_URL_USERINFO_PATTERN = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*)(?:(://)[^/\s]*@)?")


def _mask_url_userinfo(match: re.Match[str]) -> str:
    if match.group(2) is None:
        return match.group(0)
    return f"{match.group(1)}://<redacted>:<redacted>@"


# Malformed userinfo — passwords carrying an unescaped '@', space, '/', or an
# embedded newline — matched greedily to the LAST '@' before a host-shaped
# token. This engages only for mongodb(+srv)://: Mongo driver errors are the
# documented source of such echoes, and a scheme-bounded greedy run on
# generic text would collapse credential-free URLs and the prose around them
# (host, path, trailing email) on every Sentry event surface. The run is
# tempered so it never crosses a second URI's scheme, and is [^"'] (any char
# except quotes) so it still crosses embedded newlines but stops at a JSON
# string boundary — a credential echoed inside a compact JSON body must not
# fold later siblings into the mask. Same semantics as the tracing scrubbers.
_MONGO_URI_USERINFO_GREEDY_PATTERN = re.compile(
    r"(mongodb(?:\+srv)?://)((?:(?!mongodb(?:\+srv)?://)[^\"'])*)@(?=[^\s@/?#\"'][^\s@?\"']*(?:[/?#:\s\"']|$))",
    re.IGNORECASE,
)

# Fail-closed net for userinfo the two patterns above cannot reach: an
# unescaped '/' in the password ends _URL_USERINFO_PATTERN's run at the
# authority's first '/', so the '@' — and the credentials before it — sit in
# what a URL parser then reads as the path (urlsplit reports no userinfo and
# would echo the raw value back). The net engages only on a token shaped
# `scheme://user:prefix/tail@host`: the pre-path run must carry the userinfo
# ':' separator. The text between that ':' and the next '/' is captured
# because it is either a port or a password. An '@' after a non-'/' character
# masks the token in both cases, so `https://host:8443/files/report@2x.png`
# is masked whole on purpose: over-redaction costs a diagnostic, a leak is not
# recoverable. An '@' that starts a path segment masks the token only when
# that text is not all digits: `https://host:8443/@user/profile` is a port and
# keeps its text, while `https://user:pass/@host` is masked. A digits-only
# password before '/@' cannot be told from a port. An '@' inside that text
# means the authority already had real userinfo, which the substitutions above
# masked. Credential-free URLs without a ':' before the first '/' (a scoped
# npm path such as `https://registry.npmjs.org/@types/node`) never engage the
# net. Runs after the substitutions above, so a token still shaped
# `scheme://a:b/c@d` here is one they could not match. The runs stop at
# quotes and whitespace so a credential echoed inside a compact JSON body
# does not fold later siblings into the mask. mongodb(+srv) is already
# covered by the greedy pattern above, whose run crosses '/'.
# Same optional-group shape as _URL_USERINFO_PATTERN, for the same linear-time reason.
_UNREACHABLE_USERINFO_URL_PATTERN = re.compile(
    r"(?i)\b[a-z][a-z0-9+.\-]*(?:://[^:/\s\"']*:([^/\s\"']*)/([^\s\"']*))?"
)
_USERINFO_TERMINATOR_PATTERN = re.compile(r"[^/]@")
_PORT_PATTERN = re.compile(r"[0-9]+")


def _mask_unreachable_userinfo_url(match: re.Match[str]) -> str:
    after_colon = match.group(1)
    if after_colon is None:
        return match.group(0)
    if _is_unreachable_userinfo(after_colon, match.group(2)):
        return "<redacted-url>"
    return match.group(0)


def _is_unreachable_userinfo(after_colon: str, tail: str) -> bool:
    if _USERINFO_TERMINATOR_PATTERN.search(tail):
        return True
    if "@" in tail and "@" not in after_colon and not _PORT_PATTERN.fullmatch(after_colon):
        return True
    # A kept token is not rescanned, so an embedded URL's userinfo must mask it whole.
    scheme_start = tail.find("://")
    return scheme_start >= 0 and "@" in tail[scheme_start + 3 :]


# Credential formats that carry no key name, so only their own shape marks
# them: provider API keys and Atlas service-account secrets echoed in an SDK
# error. The prefix is kept so the reader still learns which credential failed.
_OPENAI_STYLE_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")
_ATLAS_SERVICE_ACCOUNT_SECRET_PATTERN = re.compile(r"mdb_sa_sk_[A-Za-z0-9_-]+")
_PEM_PRIVATE_KEY_HEADER = re.compile(
    r"-----BEGIN (RSA |EC |OPENSSH |ENCRYPTED |DSA )?PRIVATE KEY-----"
)
_PEM_PRIVATE_KEY_FOOTER = re.compile(
    r"-----END (?:RSA |EC |OPENSSH |ENCRYPTED |DSA )?PRIVATE KEY-----"
)


def _resolve_home_dir() -> str:
    try:
        home_dir = str(Path.home())
    except (RuntimeError, KeyError):
        home_dir = os.getenv("HOME", "").strip()
    return home_dir.strip()


_HOME_DIR = _resolve_home_dir()


def init_error_reporting(
    *, surface: str, component: str | None = None, mode: str | None = None
) -> bool:
    global _ENABLED

    dsn = os.getenv("AGENTIC_SENTRY_DSN", "").strip()
    _ENABLED = sentry_sdk is not None and os.getenv("AGENTIC_SENTRY_ENABLED") == "1" and bool(dsn)
    if not _ENABLED:
        return False

    sentry_sdk.init(
        dsn=dsn,
        environment=os.getenv("AGENTIC_SENTRY_ENVIRONMENT", "local-dev"),
        release=os.getenv("AGENTIC_SENTRY_RELEASE") or None,
        traces_sample_rate=0.0,
        debug=os.getenv("AGENTIC_SENTRY_DEBUG") == "1",
        before_send=_before_send,
    )
    sentry_sdk.set_tag("surface", surface)
    if component:
        sentry_sdk.set_tag("component", component)
    if mode:
        sentry_sdk.set_tag("mode", mode)

    return True


def capture_exception(exc: BaseException, *, summary: str | None = None, **extra: Any) -> None:
    if not _ENABLED:
        return
    captured_exc = _exception_for_capture(exc, summary)
    with sentry_sdk.push_scope() as scope:
        if summary:
            scope.set_extra("original_exception_type", type(exc).__name__)
            scope.set_extra("original_exception_message", redact_text(str(exc)))
        for key, value in extra.items():
            scope.set_extra(key, _redact_value(value, key))
        sentry_sdk.capture_exception(captured_exc)


def capture_message(message: str, level: LogLevelStr = "error", **extra: Any) -> None:
    if not _ENABLED:
        return
    with sentry_sdk.push_scope() as scope:
        for key, value in extra.items():
            scope.set_extra(key, _redact_value(value, key))
        sentry_sdk.capture_message(redact_text(message), level=level)


def flush(timeout: float = 2.0) -> None:
    if _ENABLED:
        sentry_sdk.flush(timeout=timeout)


def summarize_subprocess_failure(exc: subprocess.CalledProcessError) -> str:
    command = _command_label(exc.cmd)
    headline = _failure_headline(subprocess_output_tail(exc))
    if headline:
        return f"{command} failed: {headline}"
    return f"{command} failed with exit {exc.returncode}"


def subprocess_output_tail(exc: subprocess.CalledProcessError) -> str:
    chunks: list[str] = []
    for value in (getattr(exc, "output", None), getattr(exc, "stderr", None)):
        if value is None:
            continue
        if isinstance(value, bytes):
            chunks.append(value.decode("utf-8", errors="replace"))
        else:
            chunks.append(str(value))
    if not chunks:
        return ""
    return _tail_text("\n".join(chunks))


def _before_send(event: Event, _hint: Hint) -> Event | None:
    event_data = cast(dict[str, Any], event)
    event_data["server_name"] = None
    if "message" in event_data:
        event_data["message"] = redact_text(str(event_data["message"]))
    for section in (
        "request",
        "user",
        "tags",
        "extra",
        "contexts",
        "exception",
        "breadcrumbs",
        "threads",
        "logentry",
        "modules",
    ):
        payload = event_data.get(section)
        if isinstance(payload, dict):
            event_data[section] = {key: _redact_value(value, key) for key, value in payload.items()}
        elif isinstance(payload, list):
            event_data[section] = [_redact_value(item) for item in payload]
    return event


def _is_usable_home_dir(home_dir: str) -> bool:
    """False when the home is the filesystem root or normalizes to it ("/",
    "//", "/..", "/." — common for passwd-less container UIDs). Replacing
    every "/" would destroy the "://" anchor the credential patterns match
    on and leak secrets into the report — the same degenerate-HOME guard as
    the CLI telemetry and the local-dev Node client.
    """
    return bool(home_dir) and os.path.normpath(home_dir).rstrip("/") != ""


def _redact_value(value: Any, key: str | None = None) -> Any:
    # A secret-named field's value is masked outright: bare secrets match no
    # inline content pattern, so the key name is the only signal.
    if key and _SECRET_KEY_PATTERN.match(key) and isinstance(value, str) and value:
        return "<redacted>"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Path):
        return redact_text(str(value))
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _redact_value(item, k) for k, item in value.items()}
    return value


def _redact_inline_secret(match: "re.Match[str]") -> str:
    keyword, separator, value = match.group(1), match.group(2), match.group(3)
    # Keep a quoted value quoted in its ORIGINAL style so a redacted body
    # stays parseable; an unterminated quoted run (length-capped input) gets
    # the closing quote back, matching the local-dev scrubbers' contract.
    if value[:1] in ('"', "'"):
        quote = value[0]
        return f"{keyword}{separator}{quote}<redacted>{quote}"
    return f"{keyword}{separator}<redacted>"


def _redact_pem_private_keys(text: str) -> str:
    """Replace each PEM private-key block, header through matching footer.

    A header/footer scan rather than a lazy ``[\\s\\S]*?`` regex: a header
    with no footer after it ends the scan, so text repeating an unmatched
    header costs one pass instead of one pass per header.
    """
    pieces: list[str] = []
    position = 0
    while True:
        header = _PEM_PRIVATE_KEY_HEADER.search(text, position)
        if header is None:
            break
        # Any key type's footer closes the block. Requiring the header's own
        # type would let an unmatched header end the scan before a complete
        # block of another type later in the text.
        footer = _PEM_PRIVATE_KEY_FOOTER.search(text, header.end())
        if footer is None:
            break
        pieces.append(text[position : header.start()])
        pieces.append("<redacted>")
        position = footer.end()
    if not pieces:
        return text
    pieces.append(text[position:])
    return "".join(pieces)


def redact_text(text: str) -> str:
    if not text:
        return text

    redacted = _redact_pem_private_keys(text)
    if _is_usable_home_dir(_HOME_DIR):
        redacted = redacted.replace(_HOME_DIR, "<home>")
    redacted = _MONGO_URI_USERINFO_GREEDY_PATTERN.sub(r"\1<redacted>:<redacted>@", redacted)
    redacted = _URL_USERINFO_PATTERN.sub(_mask_url_userinfo, redacted)
    redacted = _SECRET_INLINE_PATTERN.sub(_redact_inline_secret, redacted)
    redacted = _BEARER_PATTERN.sub(r"\1 <redacted>", redacted)
    redacted = _ATLAS_SERVICE_ACCOUNT_SECRET_PATTERN.sub("mdb_sa_sk_<redacted>", redacted)
    redacted = _OPENAI_STYLE_KEY_PATTERN.sub("sk-<redacted>", redacted)
    redacted = _UNREACHABLE_USERINFO_URL_PATTERN.sub(_mask_unreachable_userinfo_url, redacted)
    return redacted


def _exception_for_capture(exc: BaseException, summary: str | None) -> BaseException:
    if not summary:
        return exc
    wrapped = RuntimeError(redact_text(summary))
    if exc.__traceback__ is not None:
        return wrapped.with_traceback(exc.__traceback__)
    return wrapped


def _command_label(cmd: object) -> str:
    if isinstance(cmd, (list, tuple)):
        parts = [str(part) for part in cmd if str(part).strip()]
        if not parts:
            return "subprocess"
        if len(parts) >= 3 and parts[0] == "uv" and parts[1] == "pip":
            return " ".join(parts[:3])
        if len(parts) >= 2:
            return " ".join(parts[:2])
        return parts[0]
    text = str(cmd).strip()
    return text or "subprocess"


def _failure_headline(output: str) -> str:
    lines = [_normalize_failure_line(line) for line in output.splitlines()]
    normalized = [line for line in lines if line]
    for line in reversed(normalized):
        lower = line.lower()
        if (
            "failed" in lower
            or "error" in lower
            or "not found" in lower
            or "no matching" in lower
            or "exception" in lower
        ):
            return _truncate_summary_line(line)
    if not normalized:
        return ""
    return _truncate_summary_line(normalized[-1])


def _normalize_failure_line(line: str) -> str:
    cleaned = line.strip().lstrip("│>").strip()
    if cleaned.startswith("×"):
        cleaned = cleaned[1:].strip()
    if cleaned.startswith("╰─▶"):
        cleaned = cleaned[3:].strip()
    if cleaned.lower().startswith("error:"):
        cleaned = cleaned[6:].strip()
    return cleaned


def _tail_text(text: str) -> str:
    trimmed = text.strip()
    if len(trimmed) <= _MAX_OUTPUT_TAIL_CHARS:
        return trimmed
    return trimmed[-_MAX_OUTPUT_TAIL_CHARS:]


def _truncate_summary_line(line: str) -> str:
    if len(line) <= _MAX_SUMMARY_LINE_LENGTH:
        return line
    return line[: _MAX_SUMMARY_LINE_LENGTH - 3] + "..."
