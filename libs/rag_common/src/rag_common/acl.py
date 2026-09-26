"""The one place that decides who may read a page. Shared by retrieve (filter before ranking) and evals
(leak check), so the rule exists once. Deterministic, no network, no LLM.

Rule (Confluence semantics): a principal may read a page only if the page is in the snapshot, AND a space
reader entry matches, AND at every read level (the page and each restricted ancestor) at least one entry
matches. OR within a level, AND across levels. Everything unknown grants nothing (fail closed).
"""
import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import ValidationError

from rag_common import check

ACCOUNT_ID = re.compile(r"[A-Za-z0-9:_-]{1,128}")  # used with fullmatch: `$` would accept a trailing newline
LICENSED_CLASS = "ALL_LICENSED_USERS"
MAX_FUTURE_S = 60  # tolerated clock skew between the ingest host and the reader; more than this is "future"


class AclUnavailable(ValueError):
    """The snapshot cannot be trusted. `reason` is one of missing, invalid, stale, future (for the log line).
    The message never holds snapshot content."""

    def __init__(self, reason: str):
        super().__init__(f"acl snapshot unavailable: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class Principal:
    """Who is asking. account_id None is the built-in `open`: a licensed user in no restriction or group."""
    account_id: str | None
    licensed: bool = True
    guest: bool = False


OPEN = Principal(None, licensed=True, guest=False)


def parse_principal(text: str) -> Principal:
    """"open" or "account:<accountId>". ValueError on anything else (the caller refuses to start)."""
    if text == "open":
        return OPEN
    if text.startswith("account:") and ACCOUNT_ID.fullmatch(text[len("account:"):]):
        return Principal(text[len("account:"):])
    raise ValueError("principal must be 'open' or 'account:<accountId>' (letters, digits, : _ -)")


def principal_ref(principal: Principal, key: str | bytes) -> str:
    """Log pseudonym: "open", or the first 12 hex chars of HMAC-SHA256(key, account_id). Never the account id.
    An empty key is refused: without a secret the pseudonym is a plain hash anyone can brute-force."""
    if principal.account_id is None:
        return "open"
    key = key.encode() if isinstance(key, str) else key
    if not key:
        raise ValueError("ACL_PSEUDONYM_KEY is empty")
    return hmac.new(key, principal.account_id.encode(), hashlib.sha256).hexdigest()[:12]


@dataclass(frozen=True)
class Snapshot:
    """A validated acl_snapshot.v1 document (see contracts/). `data` is the parsed JSON."""
    data: dict

    @property
    def synced_at(self) -> datetime:
        return datetime.fromisoformat(self.data["synced_at"])


def load_snapshot(path: Path, max_age_s: float, now: datetime | None = None) -> Snapshot:
    """Read and validate the snapshot. AclUnavailable if the file is missing, unreadable, breaks the contract,
    is older than max_age_s, or is dated more than MAX_FUTURE_S ahead of `now` (default: the current UTC time).
    ValueError (a caller bug, not AclUnavailable) if max_age_s is not finite and > 0, or `now` is naive."""
    if not (isinstance(max_age_s, (int, float)) and math.isfinite(max_age_s) and max_age_s > 0):
        raise ValueError("max_age_s must be a finite number > 0")
    if now is not None and now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise AclUnavailable("missing") from None
    except (OSError, ValueError, RecursionError):
        raise AclUnavailable("invalid") from None
    try:
        check(data, "acl_snapshot.v1")
    except ValidationError:
        raise AclUnavailable("invalid") from None
    snap = Snapshot(data)
    try:
        age = ((now or datetime.now(timezone.utc)) - snap.synced_at).total_seconds()
    except (ValueError, OverflowError):  # a timestamp the contract allows but datetime cannot represent
        raise AclUnavailable("invalid") from None
    if age > max_age_s:
        raise AclUnavailable("stale")
    if age < -MAX_FUTURE_S:
        raise AclUnavailable("future")
    return snap


def _matches(principal: Principal, entry: dict, groups: dict) -> bool:
    kind, ident = entry.get("type"), entry.get("id")
    if kind == "user":
        return principal.account_id is not None and principal.account_id == ident
    if kind == "group":
        return principal.account_id is not None and principal.account_id in groups.get(ident, {}).get("members", ())
    if kind == "access-class":  # only ALL_LICENSED_USERS grants; a guest never rides on it; ANONYMOUS etc. grant nothing
        return ident == LICENSED_CLASS and principal.licensed and not principal.guest
    return False  # role and any unknown type


def can_read(principal: Principal, page_id: str, snap: Snapshot) -> bool:
    page = snap.data["pages"].get(page_id)
    if page is None:
        return False  # absent from the snapshot: denied to everyone, the owner included
    space = snap.data["spaces"].get(page["space_id"])
    groups = snap.data["groups"]
    if space is None or not any(_matches(principal, r, groups) for r in space["readers"]):
        return False
    return all(any(_matches(principal, e, groups) for e in level) for level in page["read_levels"])


def allowed_pages(principal: Principal, snap: Snapshot) -> frozenset[str]:
    return frozenset(pid for pid in snap.data["pages"] if can_read(principal, pid, snap))


def page_version(snap: Snapshot, page_id: str) -> int | None:
    """The Confluence version the snapshot recorded, or None if the page is absent."""
    page = snap.data["pages"].get(page_id)
    return page["version"] if page else None
