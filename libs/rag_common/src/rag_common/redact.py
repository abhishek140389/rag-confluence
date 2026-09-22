"""Blank out secret-shaped text before it is stored or shown.

High-confidence patterns only: matched text is replaced with [REDACTED:kind] so the sentence
stays readable. This lowers the risk of a leaked credential reaching the index; it is not a
guarantee every secret is caught, and it does nothing about the secret still being live in
Confluence. See plan.md "Next up" section A and github issue #5.

Patterns are ordered: url-credentials and private-key run first because they can contain
substrings (e.g. long hex/base64 runs) that the generic labelled-secret pattern would also
match, and replacing the whole match first avoids a doubled or partial redaction."""
import re

# (kind, compiled pattern). Each pattern's captured groups (if any) are kept, only the secret
# part is replaced. re.DOTALL on private-key so the multi-line block matches in one go.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("url-credentials", re.compile(r"(?<=://)[^\s/@:]+:[^\s/@]+(?=@)")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("sonarqube-token", re.compile(r"\bsq[apu]_[0-9a-f]{20,}\b")),
    ("github-token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{30,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # label = value / label: value, value at least 8 chars so "password: " alone is not flagged
    ("labelled-secret", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|token|api[_-]?key)\b\s*[:=]\s*(\S{8,})"
    )),
]


def redact(text: str) -> tuple[str, list[str]]:
    """-> (clean_text, [kind, ...]) in the order matches were found. Idempotent: redacting
    already-redacted text returns it unchanged with no findings."""
    if "[REDACTED:" in text:
        return text, []
    found: list[str] = []

    def clean(kind: str, s: str) -> str:
        def sub(m: re.Match) -> str:
            found.append(kind)
            if m.groups():  # labelled-secret: keep "label = " or "label: ", replace only the value
                return m.group(0)[: m.start(1) - m.start(0)] + f"[REDACTED:{kind}]"
            return f"[REDACTED:{kind}]"
        return pattern.sub(sub, s)

    for kind, pattern in _PATTERNS:
        text = clean(kind, text)
    return text, found
