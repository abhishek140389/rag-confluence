import logging
import os
import sys
from pathlib import Path

from .client import ConfluenceClient
from .sync import _load_state, sync, sync_attachments


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # httpx logs every request URL at INFO, including the signed, time-limited download URL a
    # redirect exposes in its query string. Never let that reach the log (decision 9).
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> int:
    _configure_logging()
    try:
        client = ConfluenceClient(
            os.environ["CONFLUENCE_BASE_URL"],
            os.environ["CONFLUENCE_EMAIL"],
            os.environ["CONFLUENCE_API_TOKEN"],
        )
    except KeyError as e:
        print(f"missing env var {e}; see .env.example", file=sys.stderr)
        return 2
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    space_id = os.environ.get("CONFLUENCE_SPACE_ID") or None
    try:
        sync(client, data_dir, space_id)
        page_state = _load_state(data_dir / "raw" / "_state.json")
        known_page_ids = {pid: meta["space_id"] for pid, meta in page_state.items()}
        sync_attachments(client, data_dir, known_page_ids, space_id)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
