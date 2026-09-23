"""Blank out secret-shaped text before it is stored or shown.

High-confidence patterns only: matched text is replaced with [REDACTED:kind] so the sentence
stays readable. This lowers the risk of a leaked credential reaching the index; it is not a
guarantee every secret is caught, and it does nothing about the secret still being live in
Confluence. See plan.md "Next up" section A and github issue #5.

Known gaps, not covered (checked and left out of scope, not silently missed): Google API keys,
Stripe/npm/PyPI/GitLab tokens, a bare opaque Bearer token with no JWT shape, a database URL with
no http(s) scheme. Adding one of these is a one-line pattern if it turns up in real pages.

Known residual limit: private-key redaction is bounded and fast for realistic pages (checked at
100KB with 100 stray BEGIN markers and no END, well within a real page). An adversarial page with
many thousands of BEGIN lines and no END is still slow, since Python's backtracking engine retries
the bounded scan at every occurrence. A real wiki page will not have that shape; not fixed further.

Patterns run in a fixed list, each rewriting the string in place before the next pattern sees it.
Two patterns (url-credentials, labelled-secret) match on structure or a preceding label rather
than a fixed prefix, so they could in principle re-match an earlier pattern's own [REDACTED:...]
output (on a second call, or a later pattern in this same call seeing an earlier pattern's already-
redacted text). Both carry a negative lookahead so they refuse to start, or extend, into a
[REDACTED: marker. The other patterns match a fixed literal prefix (AKIA, xox, gh?_, sq?_, eyJ)
that a marker string can never contain, so they need no such guard."""
import hashlib
import json
import re

MARKER_GUARD = r"(?!\[REDACTED:)"  # never start (or extend) a match into an existing marker

# (kind, compiled pattern). Each pattern's captured group (if any) marks where the *value* starts;
# everything up to there (the label and separator) is kept, only the value is replaced.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("url-credentials", re.compile(
        rf"(?<=://){MARKER_GUARD}[^\s/@:]*:(?:{MARKER_GUARD}\S)*?(?=@[^\s@/]+(?:[/:?#\s]|$))"
    )),
    # Bounded body (not .*?/DOTALL with no limit) so a page with many BEGIN lines and no matching
    # END cannot force a quadratic scan; a truncated key (no END at all) is still redacted to \Z.
    ("private-key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]{0,20000}?(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"
    )),
    ("sonarqube-token", re.compile(r"\bsq[apu]_[0-9a-f]{20,}\b")),
    ("github-token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{30,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # label = value / label: value / DB_PASSWORD=.../ "password": "...". \b or a leading "_" so an
    # env-style prefix (DB_PASSWORD) still counts as a label boundary. Optional quote either side of
    # the separator for JSON/YAML. Value stops before whitespace, a quote or an angle bracket (so it
    # cannot swallow a following HTML tag with no space in between); at least 8 characters so
    # "password: " alone, or a short placeholder, is not flagged. The trailing MARKER_GUARD rejects
    # the whole match (not just shortens it) when the {8,} minimum happens to be satisfied by
    # ordinary text sitting right before an earlier pattern's marker (e.g. "password=https://" then
    # "[REDACTED:url-credentials]"): without it, "https://" alone (8 chars) would be captured as a
    # bogus "secret" and the real marker would be doubled up behind it.
    ("labelled-secret", re.compile(
        r"""(?i)(?:\b|_)(?:password|passwd|pwd|secret|token|api[_-]?key)\b["']?[ \t]*[:=][ \t]*["']?"""
        rf"""((?:{MARKER_GUARD}[^\s"'<>]){{8,}}){MARKER_GUARD}"""
    )),
]


def redact(text: str) -> tuple[str, list[str]]:
    """-> (clean_text, [kind, ...]) in the order matches were found."""
    found: list[str] = []

    def clean(kind: str, pattern: re.Pattern, s: str) -> str:
        def sub(m: re.Match) -> str:
            found.append(kind)
            if m.groups():  # labelled-secret: keep "label = " or "label: ", replace only the value
                return m.group(0)[: m.start(1) - m.start(0)] + f"[REDACTED:{kind}]"
            return f"[REDACTED:{kind}]"
        return pattern.sub(sub, s)

    for kind, pattern in _PATTERNS:
        text = clean(kind, pattern, text)
    return text, found


def redact_section(section: dict) -> tuple[dict, list[str]]:
    """Redact both the text and the heading path (a heading could itself carry a secret).
    Shared by parse (page sections) and extract (attachment sections): one implementation,
    used wherever a {heading_path, markdown} section is produced."""
    markdown, found_md = redact(section["markdown"])
    heading_path, found_hp = [], []
    for h in section["heading_path"]:
        clean, f = redact(h)
        heading_path.append(clean)
        found_hp += f
    return {"heading_path": heading_path, "markdown": markdown}, found_md + found_hp


def patterns_fingerprint() -> str:
    """Stable hash of the current _PATTERNS table (kind, pattern text, flags). Changes whenever a
    pattern is added, removed or edited, so a cache keyed on this fingerprint is invalidated the
    moment redaction rules change (see extract's cache in decision 12 of the attachment brief)."""
    table = [(kind, pattern.pattern, pattern.flags) for kind, pattern in _PATTERNS]
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
