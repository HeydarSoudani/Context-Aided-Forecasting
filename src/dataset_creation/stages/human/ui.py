"""Stage human: the annotation page, on this computer only (127.0.0.1). Python's own web server, nothing to install.

    GET  /                  page.html
    GET  /api/people        the names there are
    GET  /api/work?name=    the items, the questions in order, the person's own answers
    POST /api/answer        one click: written to src/dataset_creation/annotations/human/<name>.jsonl at once

The page gets human.jsonl alone: the server never opens llm.jsonl. It does not show who else answered what; it only
lists the questions people disagree on (section "Disagreements"), without their answers.

The first section is the only one that hides the outcome, and the same case comes back in many items. So nothing that shows
an outcome is asked before a person has graded all pairs: the page locks the other sections, and "Disagreements" offers
only grades of pairs until then.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.stages.human import answers
from dataset_creation.stages.human.sample import KINDS, files, rows

HERE = Path(__file__).parent
SECTIONS = {"pair": "Documents before the outcome", "leak": "Do these documents reveal the outcome?",
            "article": "Documents after the outcome", "case": "Cases"}


def load(datasets: tuple[str, ...]) -> list[dict]:
    """The items of the datasets in the order everyone gets them: by kind, what was drawn first first, and within that
    mixed (the id is a hash), so that whoever stops early has still seen every dataset."""
    items = [i for d in datasets for i in rows(files(DatasetPaths(d))["items"])]
    return sorted(items, key=lambda i: (KINDS.index(i["kind"]), i["batch"], i["id"]))


class App:
    def __init__(self, items: list[dict]):
        self.items, self.lock = items, threading.Lock()
        self.questions = {i["id"]: dict(answers.steps(i)) for i in items}

    def work(self, name: str) -> dict:
        everyone = answers.read_all()
        own = everyone.get(name, {})
        steps = {s: [] for s in SECTIONS}
        for i in self.items:
            for q in self.questions[i["id"]]:
                steps["leak" if q == "leak" else i["kind"]].append([i["id"], q])
        sections = [{"id": s, "title": title, "steps": steps[s]} for s, title in SECTIONS.items()]
        graded = all((i, q) in own for i, q in steps["pair"])
        differ = [[i["id"], q] for i in self.items for q in answers.disagreements(i, everyone)
                  if ((i["id"], q) not in own or own[i["id"], q].get("mode") == answers.TIEBREAK) and (graded or [i["id"], q] in steps["pair"])]
        sections.append({"id": answers.TIEBREAK, "title": "Disagreements", "steps": differ})
        return {"items": {i["id"]: i for i in self.items}, "asks": self.questions, "questions": answers.QUESTIONS,
                "sections": [s for s in sections if s["steps"]],
                "answers": {f"{i}|{q}": {"answer": r["answer"], "comment": r.get("comment", "")}
                            for (i, q), r in own.items() if q in self.questions.get(i, {})}}

    def answer(self, body: dict) -> dict:
        name, item, q, value = answers.person(str(body.get("name", ""))), body.get("item"), body.get("q"), body.get("answer")
        question = self.questions.get(item, {}).get(q)
        if not name or question is None or value not in (*answers.values(question), answers.CANT_TELL):
            raise ValueError("not an answer to a question of this sample")
        with self.lock:
            before = answers.read(name).get((item, q))
            if before and answers.QUESTIONS[question].get("final"):
                raise ValueError("this answer is final")
            # an answer that settled a disagreement stays one, also when it is changed in the question's own section
            mode = answers.TIEBREAK if answers.TIEBREAK in (body.get("section"), (before or {}).get("mode")) else ""
            return answers.add(name, item, q, value, str(body.get("comment") or "").strip()[:2000], float(body.get("seconds") or 0), mode)


def handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send(self, status: int, content: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def json(self, value, status: int = 200) -> None:
            self.send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/":
                page = (HERE / "page.html").read_text(encoding="utf-8")
                guideline = (HERE / "guideline.html").read_text(encoding="utf-8")
                self.send(200, page.replace("<!-- guideline.html -->", guideline).encode(), "text/html")
            elif url.path == "/api/people":
                self.json(answers.people())
            elif url.path == "/api/work":
                name = answers.person(parse_qs(url.query).get("name", [""])[0])
                if not name:
                    return self.json({"error": "a name needs a letter or a digit"}, 400)
                answers.register(name)
                self.json({"name": name, **app.work(name)})
            else:
                self.json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path != "/api/answer" or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.json({"error": "not found"}, 404)
            try:
                self.json(app.answer(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))))
            except (ValueError, TypeError) as e:
                self.json({"error": str(e)}, 400)

        def log_message(self, *args) -> None:
            pass
    return Handler


def server(datasets: tuple[str, ...], port: int) -> ThreadingHTTPServer:
    items = load(datasets)
    if not items:
        raise SystemExit("nothing to annotate: draw the sample first (build_dataset.py --stage human)")
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler(App(items)))
    except OSError as e:
        raise SystemExit(f"port {port}: {e.strerror}. Is the page already open in another terminal? Otherwise take another --port")
