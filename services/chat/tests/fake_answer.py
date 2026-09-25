"""Fake answer service for tests and the browser check. Invented data only.
Run: python tests/fake_answer.py PORT   (or python -m fake_answer PORT from tests/)
Question "refuse" gets a refusal; "twochunks" (one page, two headings) and "markdown" exercise grouping and rendering, "deeplink" inline [n] links, "plainpage" many markers to one page without a heading (muted, not links), "codeblock" headings, a fenced block and inline code; "xss" gets hostile-looking text and URLs the page must render inert."""
import sys
import threading

from rag_common import http as h

CONF = "https://wiki.example.test/wiki/spaces/ENG/pages"
XSS = "<img src=x onerror=alert(1)> and <script>alert(1)</script> see [1] [2] [3]"


def answer_for(req: dict) -> dict:
    q = req["question"].strip()
    base = {"schema_version": 1, "request_id": req["request_id"], "prompt_version": "answer.v1",
            "timings_ms": {"retrieve": 1, "llm": 2, "total": 3}}
    if q == "refuse":
        return {**base, "answer": "", "refused": True, "refusal_reason": "weak_retrieval", "citations": []}
    cites = [{"n": 1, "chunk_id": "c1", "page_id": "11", "url": f"{CONF}/11", "title": "Deploy runbook"},
             {"n": 2, "chunk_id": "c2", "page_id": "22", "url": f"{CONF}/22", "title": "Rollback steps"}]
    text = "Run the sync job [1], then roll back with the documented steps [2].\nSecond line kept."
    if q == "twochunks":
        text = "Set up the author first [3][4], then publish [5]."
        cites = [{"n": 3, "chunk_id": "c3", "page_id": "11", "url": f"{CONF}/11#Rollback", "title": "Deploy runbook"},
                 {"n": 4, "chunk_id": "c4", "page_id": "11", "url": f"{CONF}/11#Preflight", "title": "Deploy runbook"},
                 {"n": 5, "chunk_id": "c5", "page_id": "55", "url": f"{CONF}/55", "title": "Publish steps"}]
    if q == "deeplink":
        text = "Roll back first [1], then check preflight [2]. Nothing backs [9] and [1000] and [1,2]."
        cites = [{"n": 1, "chunk_id": "c1", "page_id": "11", "url": f"{CONF}/11#Rollback", "title": "Deploy runbook"},
                 {"n": 2, "chunk_id": "c2", "page_id": "11", "url": f"{CONF}/11#Preflight", "title": "Deploy runbook"}]
    if q == "plainpage":
        text = ("Start the job [1][2], check the logs [3], then restart [1]. Repeat the check [2][3] and confirm [1].\n\n"
                "- Verify [1]\n- Verify again [2]\n- Finish [3]")
        cites = [{"n": n, "chunk_id": f"c{n}", "page_id": "11", "url": f"{CONF}/11", "title": "Deploy runbook"} for n in (1, 2, 3)]
    if q == "markdown":
        text = ("Here is the **short version** [1].\n\n1. Install the **runtime** [1]\n2. Configure the sync job\n"
                "3. Run it [2]\n\nThings to avoid:\n- Skipping the **backup**\n* Editing live pages\n\nThat is all, see [2].")
    if q == "codeblock":
        long = "x" * 200
        text = ("# Creating a Project and Running the Final Command\n\n## How to Create a Project [1]\n\n"
                "1. Open the `projects` page\n2. Run the scan\n\n"
                "```bash\nscan --key [REDACTED:sonarqube-token] --out <dir> && echo \"a & b\"\n"
                f"# {long}\n```\n\nThen call `sync()` [2] and you are done.")
    if q == "xss":
        text = XSS
        cites = [{"n": 1, "chunk_id": "c1", "page_id": "11", "url": "javascript:alert(1)", "title": "<b>bold</b> js link"},
                 {"n": 2, "chunk_id": "c2", "page_id": "22", "url": "https://evil.example.test/x", "title": "Other host"},
                 {"n": 3, "chunk_id": "c3", "page_id": "33", "url": f"{CONF}/33", "title": "Good link"}]
    return {**base, "answer": text, "refused": False, "citations": cites, "model_id": "fake-model"}


def make(port: int = 0, seen: list | None = None):
    def handler(req: dict) -> dict:
        if seen is not None:
            seen.append(req)
        return answer_for(req)
    return h.make_server({"POST /answer": h.Route("answer_request.v1", "answer_response.v1", handler)},
                         port=port, threaded=True, service="fake-answer")


if __name__ == "__main__":
    srv = make(int(sys.argv[1]))
    print(f"fake answer on http://127.0.0.1:{srv.server_address[1]}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
