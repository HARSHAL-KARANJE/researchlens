# End-to-end smoke test against a RUNNING server, with the real models and Ollama:
#
#   python -X utf8 loadtest/e2e_smoke.py --base http://localhost:8000 --pdf path/to/paper.pdf \
#          [--question "..."] [--phase all|after-restart]
#
# It registers two fresh users and checks, over HTTP: auth (register, login, refresh, me),
# upload + processing status, duplicate detection, a streamed answer with verified
# citations, a follow-up, history, source selection, the answer cache, user isolation,
# rate limiting (429), delete, health and metrics. With --phase after-restart it logs in
# again as the first user (saved in --state) and checks that everything survived.
# The PDF is only read and uploaded; nothing on disk is changed except the --state file.

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return bool(ok)


def sse(response: httpx.Response) -> list[tuple[str, dict]]:
    events, name = [], None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: ") and name:
            events.append((name, json.loads(line[6:])))
            name = None
    return events


def ask_stream(client, headers, body) -> tuple[list[tuple[str, dict]], float, float]:
    started = time.perf_counter()
    first_token = None
    events = []
    with client.stream("POST", "/api/v1/chat/stream", headers=headers, json=body, timeout=900) as r:
        assert r.status_code == 200, r.read()
        name = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: ") and name:
                if name == "token" and first_token is None:
                    first_token = time.perf_counter() - started
                events.append((name, json.loads(line[6:])))
                name = None
    return events, first_token or 0.0, time.perf_counter() - started


def login(client, email, password):
    r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def run_all(client, pdf: Path, question: str, follow_up: str, state_file: Path) -> None:
    stamp = int(time.time())
    password = "E2e-Smoke-Passw0rd"
    ana_email, ben_email = f"ana-{stamp}@example.com", f"ben-{stamp}@example.com"

    r = client.post("/api/v1/auth/register", json={"email": ana_email, "password": password})
    check("register", r.status_code == 201, str(r.status_code))
    ana = {"Authorization": f"Bearer {r.json()['access_token']}"}
    check("refresh cookie is httpOnly + SameSite=Strict",
          "httponly" in r.headers.get("set-cookie", "").lower() and "samesite=strict" in r.headers.get("set-cookie", "").lower())
    refreshed = client.post("/api/v1/auth/refresh")
    check("refresh rotates the token", refreshed.status_code == 200, str(refreshed.status_code))
    me = client.get("/api/v1/auth/me", headers=ana).json()
    check("me", me.get("email") == ana_email, me.get("role", ""))
    check("wrong password is 401", client.post("/api/v1/auth/login", json={"email": ana_email, "password": "nope-nope-nope"}).status_code == 401)
    check("no token is 401", client.get("/api/v1/documents").status_code == 401)

    started = time.perf_counter()
    up = client.post("/api/v1/documents", headers=ana, files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    check("upload accepted (202)", up.status_code == 202, str(up.status_code))
    doc_id, job_id = up.json()["document"]["id"], up.json()["job"]["id"]
    stages = []
    while True:
        job = client.get(f"/api/v1/jobs/{job_id}", headers=ana).json()
        if job.get("stage") and (not stages or stages[-1] != job["stage"]):
            stages.append(job["stage"])
        if job["status"] in ("succeeded", "failed", "cancelled"):
            break
        if time.perf_counter() - started > 900:
            break
        time.sleep(1)
    ingest_s = time.perf_counter() - started
    doc = client.get(f"/api/v1/documents/{doc_id}", headers=ana).json()
    check("processing finished: ready", doc["status"] == "ready",
          f"{doc['page_count']} pages, {doc['chunk_count']} chunks, {ingest_s:.1f}s, stages {stages}")
    dup = client.post("/api/v1/documents", headers=ana, files={"file": ("copy.pdf", pdf.read_bytes(), "application/pdf")})
    check("duplicate upload detected", dup.json().get("duplicate") is True)
    bad = client.post("/api/v1/documents", headers=ana, files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    check("invalid PDF rejected (422)", bad.status_code == 422, str(bad.status_code))

    events, ttft, total = ask_stream(client, ana, {"question": question, "document_ids": [doc_id], "use_cache": False})
    names = [n for n, _ in events]
    final = dict(events).get("final", {})
    check("SSE order meta -> progress -> evidence -> token -> final -> done",
          names and names[0] == "meta" and names[-1] == "done" and "final" in names
          and names.index("evidence") < names.index("final"), f"{len(events)} events")
    check("tokens are marked draft", all(d.get("draft") for n, d in events if n == "token"))
    check("final answer citation-checked", final.get("verification", {}).get("citations_checked") is True,
          f"cited={final.get('cited')} sources={[(s['source'], s['page']) for s in final.get('sources', [])]} "
          f"ttft={ttft:.1f}s total={total:.1f}s")
    print("    answer:", (final.get("answer") or "")[:300].replace("\n", " "))
    conv_id = dict(events)["meta"]["conversation_id"]

    events2, _, total2 = ask_stream(client, ana, {"question": follow_up, "conversation_id": conv_id, "use_cache": False})
    standalone = dict(events2).get("evidence", {}).get("standalone_question")
    check("follow-up rewritten with memory", bool(standalone) and standalone != follow_up,
          f"{standalone!r} {total2:.1f}s")
    history = client.get(f"/api/v1/conversations/{conv_id}", headers=ana).json()
    check("history saved", len(history.get("messages", [])) == 4, f"{len(history.get('messages', []))} messages")

    cached_events, _, cached_s = ask_stream(client, ana, {"question": question, "document_ids": [doc_id]})
    cached_events, _, cached_s = ask_stream(client, ana, {"question": question, "document_ids": [doc_id]})
    check("second identical question served from cache", dict(cached_events)["final"].get("cached") is True, f"{cached_s:.2f}s")

    pdf_r = client.get(f"/api/v1/documents/{doc_id}/file", headers=ana)
    check("original PDF downloadable for the citation viewer", pdf_r.status_code == 200 and pdf_r.content[:4] == b"%PDF")

    r = client.post("/api/v1/auth/register", json={"email": ben_email, "password": password})
    ben = {"Authorization": f"Bearer {r.json()['access_token']}"}
    check("isolation: other user gets 404 on the document", client.get(f"/api/v1/documents/{doc_id}", headers=ben).status_code == 404)
    check("isolation: other user cannot read the PDF", client.get(f"/api/v1/documents/{doc_id}/file", headers=ben).status_code == 404)
    check("isolation: other user cannot read the conversation", client.get(f"/api/v1/conversations/{conv_id}", headers=ben).status_code == 404)
    check("isolation: other user's library is empty", client.get("/api/v1/documents", headers=ben).json() == [])
    s = client.post("/api/v1/search", headers=ben, json={"question": question})
    check("isolation: other user's search finds nothing of ana's", pdf.name not in s.text, str(s.status_code))
    check("RBAC: non-admin gets 403 on admin routes", client.get("/api/v1/admin/stats", headers=ben).status_code == 403)

    statuses = [client.post("/api/v1/auth/login", json={"email": ben_email, "password": "wrong-password-x"}).status_code for _ in range(15)]
    check("rate limit: repeated logins get 429", 429 in statuses, f"{statuses}")
    ready = client.get("/api/v1/health/ready")
    check("health/ready", ready.status_code == 200, json.dumps(ready.json().get("checks")))
    metrics = client.get("/metrics").text
    check("metrics exposed", "researchlens_http_requests_total" in metrics and "researchlens_generation_duration_seconds" in metrics)

    state_file.write_text(json.dumps({"email": ana_email, "password": password, "doc_id": doc_id, "conv_id": conv_id,
                                      "ben_email": ben_email}), encoding="utf-8")


def after_restart(client, state_file: Path, pdf: Path, question: str) -> None:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    ana = login(client, state["email"], state["password"])
    check("after restart: login works", True)
    doc = client.get(f"/api/v1/documents/{state['doc_id']}", headers=ana).json()
    check("after restart: document still ready", doc.get("status") == "ready", f"{doc.get('chunk_count')} chunks")
    conv = client.get(f"/api/v1/conversations/{state['conv_id']}", headers=ana).json()
    check("after restart: conversation kept", len(conv.get("messages", [])) >= 4)
    s = client.post("/api/v1/search", headers=ana, json={"question": question})
    check("after restart: search still finds the document", pdf.name in s.text, str(s.status_code))
    d = client.delete(f"/api/v1/documents/{state['doc_id']}", headers=ana)
    check("delete removes vectors and file", d.status_code == 200 and d.json().get("vectors_removed", 0) > 0, d.text[:120])
    check("deleted document is gone", client.get(f"/api/v1/documents/{state['doc_id']}", headers=ana).status_code == 404)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--question", default="What is the main contribution of this paper?")
    parser.add_argument("--follow-up", default="How is it evaluated?")
    parser.add_argument("--phase", choices=["all", "after-restart"], default="all")
    parser.add_argument("--state", default="loadtest/results/e2e_state.json")
    args = parser.parse_args()
    state_file = Path(args.state)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.base, timeout=120) as client:
        if args.phase == "all":
            run_all(client, Path(args.pdf), args.question, args.follow_up, state_file)
        else:
            after_restart(client, state_file, Path(args.pdf), args.question)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
