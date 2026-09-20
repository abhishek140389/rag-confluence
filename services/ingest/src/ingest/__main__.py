import logging
import os
import sys
from pathlib import Path

from .client import ConfluenceClient
from .sync import sync


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        client = ConfluenceClient(
            os.environ["CONFLUENCE_BASE_URL"],
            os.environ["CONFLUENCE_EMAIL"],
            os.environ["CONFLUENCE_API_TOKEN"],
        )
    except KeyError as e:
        print(f"missing env var {e}; see .env.example", file=sys.stderr)
        return 2
    try:
        sync(client, Path(os.environ.get("DATA_DIR", "data")), os.environ.get("CONFLUENCE_SPACE_ID") or None)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
