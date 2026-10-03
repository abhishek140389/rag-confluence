"""Blank out secret-shaped text before it is stored or shown.

High-confidence patterns only: matched text is replaced with [REDACTED:kind] so the sentence
stays readable. This lowers the risk of a leaked credential reaching the index; it is not a
guarantee every secret is caught, and it does nothing about the secret still being live in
Confluence. See plan.md "Next up" section A and github issue #5.

Known gaps, not covered (checked and left out of scope, not silently missed): Google API keys,
Stripe/npm/PyPI/GitLab tokens, a bare opaque Bearer token with no JWT shape, a database URL with
no http(s) scheme, a private-key body whose first line was cropped away or OCR-garbled beyond
l/1/I confusion (no header and no known prefix left to anchor on), and a cropped credentialed URL
whose token contains "/", is under 16 chars, has no digit, or is itself wrapped onto the next
line. Adding one of these is a one-line pattern if it turns up in real pages.

Credential-pair usernames are redacted only when a username/login field is followed within a few
lines by a password field. Ordinary usernames in non-credential contexts stay readable.

Known residual limit: private-key redaction is bounded and fast for realistic pages (checked at
100KB with 100 stray BEGIN markers and no END, well within a real page). An adversarial page with
many thousands of BEGIN lines and no END is still slow, since Python's backtracking engine retries
the bounded scan at every occurrence. A real wiki page will not have that shape; not fixed further.
Separately, the existing url-credentials pattern also has a checked-and-left-out-of-scope slowdown
on an adversarial page that is one long whitespace-free run of "://" with no closing "@" (measured:
20000 repeats/~60KB takes ~13s, 50000 repeats takes ~85s); the new prefix-anchored fallback pattern
added alongside it is fast on the same input (0.002s), and no real page has this shape, so the
existing pattern is not fixed further.

Patterns run in a fixed list, each rewriting the string in place before the next pattern sees it.
Two patterns (url-credentials, labelled-secret) match on structure or a preceding label rather
than a fixed prefix, so they could in principle re-match an earlier pattern's own [REDACTED:...]
output (on a second call, or a later pattern in this same call seeing an earlier pattern's already-
redacted text). Both carry a negative lookahead so they refuse to start, or extend, into a
[REDACTED: marker. The new url-credentials fallback (the cropped-before-@host case) is likewise
structural, not a fixed literal, so it carries the same guard and is grouped with these two. The
other patterns match a fixed literal prefix (AKIA, xox, gh?_, sq?_, eyJ) that a marker string can
never contain, so they need no such guard against re-matching their own output. The new
prefix-anchored private-key pattern (the cropped-header case) is also a fixed-literal-prefix
pattern (b3B.bnNzaC.rZXktdjE / M..IBAAK / M..IBADANBgkqhkiG9w0BAQEFAAS can never appear inside a
[REDACTED: marker), so it needs no guard on where it *starts* either. But its body capture (up to
8000 characters of any character, unbounded in content) has no negative lookahead against extending
*through* a marker already produced earlier in this same call, so a paragraph containing a key body followed
by another pattern's already-redacted [REDACTED:...] text would swallow that marker into the key's
redacted span. This is deliberate, not fixed: it is the same trade-off as the body capture eating
ordinary prose in the same paragraph (over-redaction of already-safe text is harmless, since the
error goes toward hiding more, not less).
Added later (OCR fix 2): the sonarqube-token pattern also accepts screenshot-misread prefixes (sgp, 5qp,
"_" read as space or hyphen or dropped), and a second labelled-secret pattern catches a value that sits
alone on a later line than its label (label line, up to 2 blank lines, value). Its value must be 20-200
chars with a lowercase, an uppercase and a digit, no space, "/" or ":", and fill its line; the value class
excludes "[" and ":" so it can never match an existing marker and stays idempotent. Known gaps for these
two: a next-line value with no lowercase, uppercase or digit class; a value containing a space, "/" or ":";
a value more than 2 blank lines below the label; a value on the same line as OCR noise; hex characters
OCR-mangled (0/o, 1/l) inside a Sonar token; "p" read as "9" (sq9_).
"""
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
    # Fallback for a URL cropped before its @host (OCR/screenshot wrap). Needs a 16+ char value with
    # both a letter and a digit, running to whitespace/closing punctuation/end, with no "/" "?" "#" "@".
    # Those rules exclude host:port (digits, or followed by a path/query) and placeholders like
    # ${GIT_TOKEN} or <token>. One interior space in the user part is allowed because OCR inserts one.
    ("url-credentials", re.compile(
        rf"(?<=://){MARKER_GUARD}[^\s/@:\[\]]*(?:[ \t][^\s/@:\[\]]+)?:{MARKER_GUARD}"
        r"(?=[\w.~%+=-]*[A-Za-z])(?=[\w.~%+=-]*\d)[\w.~%+=-]{16,}"
        r"(?=[\s)\]}>\"'`,;|]|$)"
    )),
    # Bounded body (not .*?/DOTALL with no limit) so a page with many BEGIN lines and no matching
    # END cannot force a quadratic scan; a truncated key (no END at all) is still redacted to \Z.
    ("private-key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]{0,20000}?(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"
    )),
    # A key body whose BEGIN line was cropped out of a screenshot: anchor on the fixed base64 prefix
    # that every key of that format starts with (l/1/I/| tolerated: OCR confuses them), then take the
    # rest of the paragraph (up to a blank line), bounded like private-key.
    ("private-key", re.compile(
        r"(?:b3B[lI1|]bnNzaC[lI1|]rZXktdjE"                 # OpenSSH ("openssh-key-v1")
        r"|M[I1l]{2}[A-Za-z0-9+/]{3}IBAAK"                  # PKCS#1 RSA
        r"|M[I1l]{2}[A-Za-z0-9+/]{3}IBADANBgkqhkiG9w0BAQEFAAS)"  # PKCS#8 RSA
        r"(?:(?!\n[ \t\r]*\n)[\s\S]){0,8000}"
    )),
    # sq?_ + hex. Screenshot OCR turns "_" into a space/hyphen or drops it, and misreads q as g/9 and s as 5.
    # The misread prefixes require a separator, so a bare hash that happens to start 59a... is left alone.
    ("sonarqube-token", re.compile(r"\b(?:sq[apu][_ -]?|[s5][qg9][apu][_ -])[0-9a-f]{20,}\b")),
    ("github-token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{30,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # A username in a credential record is sensitive even when it does not look like a secret.
    # Require a nearby password field to avoid redacting ordinary account names in instructions.
    ("credential-username", re.compile(
        r"(?i)(?:\b(?:username|user[ \t]+name|login)\b[ \t]*[:=]?[ \t]*(?:\r?\n[ \t]*)?)"
        r"([^\r\n]{1,120}?)(?=(?:\r?\n[^\r\n]{0,120}){0,2}\r?\n[^\r\n]{0,80}"
        r"\b(?:password|passwd|pwd)\b)"
    )),
    # Label on one line, value alone on a later line (a UI dialog read by OCR: "Password (expires ...)", blank,
    # value). Value must be 20-200 chars, contain lower+upper+digit, have no space, "/" or ":", and fill its line.
    ("labelled-secret", re.compile(
        r"(?:\b|_)(?i:password|passwd|pwd|secret|token|api[ _-]?key)\b[^\n]{0,60}\n(?:[ \t]*\n){0,2}[ \t]*"
        r"((?=\S*[a-z])(?=\S*[A-Z])(?=\S*\d)[A-Za-z0-9+=_.!@#$%^&*~-]{20,200})(?=[ \t]*(?:\n|$))"
    )),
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
            if m.groups():  # Keep the field label and surrounding text, replacing only the captured value.
                start, end = m.start(1) - m.start(0), m.end(1) - m.start(0)
                return m.group(0)[:start] + f"[REDACTED:{kind}]" + m.group(0)[end:]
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
