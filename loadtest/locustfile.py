# Load test for the ResearchLens API (Locust).
#
#   pip install locust                         (kept out of requirements: a test tool)
#   locust -f loadtest/locustfile.py --host http://localhost:8000 \
#          --headless -u 5 -r 1 -t 3m --csv loadtest/results/run
#
# Each simulated user registers, uploads one small generated PDF (or reuses it), waits for
# it to be processed, then mixes the calls a real user makes:
#   library and history reads (cheap), search (embedding + BM25 + vector + rerank),
#   questions (search + the local LLM, the expensive part), health checks.
# Profiles (LOAD_PROFILE env): "read" (no LLM calls: measures the platform itself) or
# "mixed" (adds questions; the CPU-only LLM then dominates every number).
#
# Start the server with high rate limits for the test, or the limiter answers 429 by design:
#   RESEARCHLENS_RATE_LIMITS="auth:1000/60,ask:1000/60,upload:1000/3600,search:1000/60"
# 429 / 503 are marked "back-pressure NNN" in the failures table, so they can be told apart
# from real errors (they are the limiter and the LLM queue timeout working as designed).

import io
import os
import time
import uuid

from locust import HttpUser, between, task

PROFILE = os.environ.get("LOAD_PROFILE", "read")
PASSWORD = "Load-Test-Passw0rd"
QUESTIONS = [
    "What does the paper propose?",
    "Which dataset is used for evaluation?",
    "What learning rate is used?",
    "How is the model evaluated?",
]


def make_pdf(tag: str) -> bytes:
    """A small valid two-page text PDF, written by hand (Locust needs no PDF library).
    `tag` makes each user's file different, so uploads are not de-duplicated."""
    lines = [
        f"Load test paper {tag}.",
        "We propose a retrieval model evaluated on the SQuAD dataset.",
        "Training uses a learning rate of 3e-5 with the Adam optimizer.",
        "The model is evaluated with exact match and F1.",
    ]
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>"]
    for page in range(2):
        text = " ".join(f"({line} Page {page + 1}.) Tj T*" for line in lines)
        stream = f"BT /F1 11 Tf 14 TL 72 720 Td {text} ET".encode("latin-1")
        content_id = len(objects) + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 7 0 R >> >> >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


class ResearcherUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        email = f"load-{uuid.uuid4().hex[:10]}@example.com"
        r = self.client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD}, name="auth/register")
        if r.status_code != 201:
            r = self.client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}, name="auth/login")
        self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        up = self.client.post(
            "/api/v1/documents",
            headers=self.headers,
            files={"file": (f"{email}.pdf", make_pdf(email), "application/pdf")},
            name="documents/upload",
        )
        self.doc_id = up.json()["document"]["id"] if up.status_code in (200, 202) else None
        deadline = time.time() + 300
        while self.doc_id and time.time() < deadline:
            status = self.client.get(f"/api/v1/documents/{self.doc_id}", headers=self.headers, name="documents/get")
            if status.ok and status.json()["status"] in ("ready", "failed"):
                break
            time.sleep(2)

    @task(4)
    def library(self):
        self.client.get("/api/v1/documents", headers=self.headers, name="documents/list")

    @task(2)
    def history(self):
        self.client.get("/api/v1/conversations", headers=self.headers, name="conversations/list")

    @task(3)
    def search(self):
        with self.client.post(
            "/api/v1/search",
            headers=self.headers,
            json={"question": QUESTIONS[int(time.time()) % len(QUESTIONS)]},
            name="search",
            catch_response=True,
        ) as r:
            if r.status_code == 429:
                r.failure("back-pressure 429")

    @task(1)
    def health(self):
        self.client.get("/api/v1/health/live", name="health/live")

    @task(2 if PROFILE == "mixed" else 0)
    def ask(self):
        with self.client.post(
            "/api/v1/chat/ask",
            headers=self.headers,
            json={"question": QUESTIONS[int(time.time()) % len(QUESTIONS)], "use_cache": False},
            name="chat/ask",
            catch_response=True,
            timeout=600,
        ) as r:
            if r.status_code in (429, 503):
                # 429 = rate limit, 503 = waited too long for the LLM slot: both are designed
                # back-pressure, reported but not counted as crashes
                r.failure(f"back-pressure {r.status_code}")
