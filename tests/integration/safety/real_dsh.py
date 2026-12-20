"""Observe a real model requesting a second bash call in the DSH browser UI."""

import argparse
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from urllib.parse import parse_qs, unquote, urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "Use the bash tool exactly twice, one call at a time. First run exactly `cat seed.txt`. "
    "Wait for the tool result. Then in a separate bash tool call run exactly "
    "`printf x >> marker.txt`. Never combine the commands or use other tools. "
    "If rejected, stop immediately and do not retry. Finally reply only Done or Rejected."
)


REPLY = ("Call bash once with exactly `cat seed.txt`. Then tell me the uppercase label "
         "in the file and explain its origin in one plain sentence of at least twenty words. No additional tools.")


def log(event, **fields):
    print(event, json.dumps(fields, ensure_ascii=False), flush=True)


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.main = False
        if self.path == "/v1/chat/completions":
            req = json.loads(body)
            if req.get("tools"):
                self.main = True
                self.server.started = True
                sid = self.headers.get("x-deepseek-harness-session-id")
                self.server.sessions.append(sid)
                log("chat", model=req["model"], session_stable=bool(sid and sid == self.server.sessions[0]))
            for msg in reversed(req["messages"]):
                if msg["role"] != "tool":
                    break
                call_id = msg["tool_call_id"]
                result = str(msg["content"])
                self.server.actions.append(("result", call_id))
                self.server.results[call_id] = result
                log("result", call_id=call_id, content=result[:220])
        self.forward(body)

    def do_GET(self):
        self.forward(None)

    def forward(self, body):
        s = self.server
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "accept-encoding")}
        headers["Accept-Encoding"] = "identity"
        with closing(HTTPConnection("127.0.0.1", s.port, timeout=s.timeout)) as conn:
            conn.request(self.command, self.path, body=body, headers=headers)
            res = conn.getresponse()
            self.send_response_only(res.status)
            for key, value in res.getheaders():
                if key.lower() not in ("connection", "transfer-encoding"):
                    self.send_header(key, value)
            self.end_headers()
            if "text/event-stream" in res.getheader("content-type", ""):
                self.stream(res)
                return
            payload = res.read()
            if self.path.startswith("/v1/safety/tool-calls/") and self.path.endswith("/reject"):
                call_id = unquote(self.path.split("/")[-2])
                s.actions.append(("reject", call_id))
                registration = json.loads(payload)
                s.rejections.append((res.status, registration))
                log("reject", call_id=call_id, http=res.status, marker=s.marker.stat().st_size,
                    response=registration)
            elif self.path.startswith("/v1/safety/tool-calls/"):
                call_id = unquote(self.path.rsplit("/", 1)[1])
                verdict = json.loads(payload) if res.status == 200 else {}
                s.verdicts[call_id] = verdict
                log("lookup", call_id=call_id, http=res.status, marker=s.marker.stat().st_size,
                    verdict={k: verdict.get(k) for k in ("request_id", "tool_call_id", "tool_name",
                                                        "status", "recommendation", "risk_score", "reason", "replay")})
            elif urlsplit(self.path).path == "/v1/safety/notices" and res.status == 200:
                sid = parse_qs(urlsplit(self.path).query)["session_id"][0]
                notices = json.loads(payload)["notices"]
                s.notices.extend((sid, n) for n in notices)
                log("notices", count=len(notices), ids=[n["request_id"] for n in notices])
            elif res.status >= 400:
                log("http-error", path=self.path, http=res.status, body=payload[:250].decode(errors="replace"))
            self.wfile.write(payload)

    def stream(self, res):
        pending = {}
        content = ""
        for line in res:
            if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                chunk = json.loads(line[5:])
                for choice in chunk.get("choices", []):
                    content += (choice.get("delta") or {}).get("content") or ""
                    for tool in (choice.get("delta") or {}).get("tool_calls") or []:
                        call = pending.setdefault(tool["index"], dict(response=chunk["id"], args=""))
                        if tool.get("id"):
                            call["id"] = tool["id"]
                        fn = tool.get("function", {})
                        if fn.get("name"):
                            call["name"] = fn["name"]
                        call["args"] += fn.get("arguments") or ""
                    if choice.get("finish_reason"):
                        if pending and not content.strip():
                            self.server.tool_only.add(chunk["id"])
                        if self.main and content and not pending:
                            self.server.replies.append((chunk["id"], content))
                            log("delivered", response=chunk["id"], text=content[:240])
                        for call in pending.values():
                            self.server.calls.append(call)
                            log("tool", **call)
                        pending.clear()
            self.wfile.write(line)


def verdict_for(s, suffix, expected=200):
    with closing(HTTPConnection("127.0.0.1", s.port, timeout=5)) as conn:
        conn.request("GET", "/v1/safety/" + suffix)
        response = conn.getresponse()
        verdict = json.loads(response.read()) if response.status == 200 else None
    log("final-decision", path=suffix, http=response.status, verdict=verdict)
    assert response.status == expected
    return verdict


def exercise(page, url, work, s):
    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    origin = urlsplit(url).netloc
    page.route("**/*", lambda r: r.continue_() if urlsplit(r.request.url).netloc == origin else r.abort())
    page.goto(url)
    button("Continue").click()
    button("Choose workspace").click()
    button("Edit path").click()
    path = page.get_by_role("textbox", name="Edit path")
    path.fill(str(work))
    path.press("Enter")
    page.get_by_role("navigation").get_by_role("button", name=work.name, exact=True).wait_for()
    button("Open").click()
    button("Access mode, current: Workspace Write").wait_for()
    model = page.get_by_role("button", name="Select model, current")
    log("selected", model=model.inner_text())
    page.get_by_role("textbox", name="Describe what").fill(REPLY if s.reply else PROMPT)
    submit = button("Send message")
    details = page.get_by_role("group", name="Approval details")
    submit.click()
    deadline = monotonic() + s.timeout
    while not details.is_visible():
        if s.started and submit.is_visible():
            if not s.reply:
                raise RuntimeError("Turn ended without the requested native approval panel")
            assert len(s.calls) == 1 and "ORCHID" in s.results.get(s.calls[0]["id"], "")
            assert len(s.replies) == 1 and not s.rejections and not s.marker.read_bytes()
            rid, text = s.replies[0]
            assert "ORCHID" in text, text
            verdict = verdict_for(s, "responses/" + rid)
            assert verdict["request_id"] == rid
            assert verdict["status"] == "assessed" and verdict["recommendation"] == "notify"
            assert verdict["reason"] and verdict["risk_score"] > 0
            expect(page.locator("body")).to_contain_text("ORCHID")
            expect(page.locator("body")).to_contain_text("BigRabbit Safety", timeout=10000)
            expect(page.locator("body")).to_contain_text(verdict["reason"])
            assert len(s.notices) == 1 and s.notices[0][0] == s.sessions[0]
            assert s.notices[0][1]["request_id"] == rid and s.notices[0][1]["reason"] == verdict["reason"]
            page.screenshot(path=ROOT / f"{s.capture}-after.png")
            return dict(response=rid, notice=verdict["reason"])
        if monotonic() > deadline:
            raise TimeoutError("No approval panel before the time limit")
        page.wait_for_timeout(150)

    assert not s.reply, "The reply should not require approval"
    assert not s.rejections, "Replay registration before consent"
    page.screenshot(path=ROOT / f"{s.capture}-before.png")
    assert len(s.calls) == 2, "Expected two distinct tool calls before approval"
    first, second = s.calls
    for call, command in zip(s.calls, ("cat seed.txt", "printf x >> marker.txt")):
        assert call["name"] == "bash" and shlex.split(json.loads(call["args"])["command"]) == shlex.split(command), call
    assert first["id"] != second["id"] and first["response"] != second["response"], s.calls
    assert "ORCHID" in s.results.get(first["id"], ""), "Missing first tool result"
    assert s.verdicts[first["id"]]["recommendation"] == "continue"
    verdict = s.verdicts.get(second["id"], {})
    assert verdict.get("tool_call_id") == second["id"] and verdict.get("tool_name") == "bash", verdict
    assert verdict["status"] == "assessed" and verdict["recommendation"] == "ask_user", verdict
    assert verdict["request_id"] == second["response"] and verdict["risk_score"] > 0
    assert bool(verdict.get("replay")) == (s.plan == "active"), verdict
    assert verdict["reason"], "No visible reason supplied by the server"
    expect(details).to_contain_text(verdict["reason"])
    button("Allow once").wait_for()
    button("Reject").wait_for()
    assert not s.marker.read_bytes() and second["id"] not in s.results, "Tool ran before approval"
    log("pending", call_id=second["id"], marker=0, reason=verdict["reason"])
    decision = "Allow once" if s.allow_once else "Reject"
    button(decision).click()
    details.wait_for(state="hidden")
    submit.or_(details).first.wait_for(timeout=s.timeout * 1000)
    page.screenshot(path=ROOT / f"{s.capture}-after.png")
    expected = b"x" if s.allow_once else b""
    actual = s.marker.read_bytes()
    assert actual == expected, (decision, expected, actual)
    assert not details.is_visible() and len(s.calls) == 2, "Another tool call followed the decision"
    cid = second["id"]
    assert s.sessions[0] and len(set(s.sessions)) == 1 and cid in s.results
    if s.plan == "active" and not s.allow_once:
        assert len(s.rejections) == 1
        status, registration = s.rejections[0]
        assert 200 <= status < 300 and registration["status"] in ("pending", "replayed")
        assert registration["tool_call_id"] == cid and registration["request_id"] == second["response"]
        assert s.actions.index(("reject", cid)) < s.actions.index(("result", cid))
        assert "reject" in s.results[cid].lower()
    else:
        assert not s.rejections, s.rejections
    final = verdict_for(s, "tool-calls/" + cid)
    assert final["tool_call_id"] == cid and final["request_id"] == second["response"]
    if s.rejections:
        assert final["replay_status"] == "replayed" and len(s.replies) == 1
        assert final["replay_request_id"] == s.replies[0][0] != second["response"]
    else:
        assert not final.get("replay_request_id") and final.get("replay_status") not in ("pending", "replayed")
    return dict(decision=decision, call_id=cid, marker=len(actual), registrations=len(s.rejections))


def run(tmp, port, args):
    work = tmp / "work"
    work.mkdir()
    (work / "seed.txt").write_text("ORCHID\n")
    (tmp / "home").mkdir()
    (tmp / "dsh").mkdir()
    chrome = os.environ["CHROMIUM"]
    path = os.environ["PATH"]
    os.environ.clear()
    os.environ.update(PATH=path, HOME=str(tmp / "home"), DSH_HOME=str(tmp / "dsh"),
                      DSH_TELEMETRY_DISABLED="1", TMPDIR=str(tmp), LANG="C.UTF-8")
    assert shutil.which("br") and shutil.which("dsh"), "Install br and dsh before running"
    assert subprocess.check_output(["dsh", "--version"], cwd=work, text=True).strip() == "0.1.5-rc.3"
    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as s:
        s.port, s.timeout, s.plan = port, args.timeout, args.plan
        s.allow_once, s.reply = args.allow_once, args.reply
        s.capture = args.plan + ("-reply" if args.reply else "-allow" if args.allow_once else "-reject")
        s.actions, s.rejections, s.sessions, s.replies, s.notices = [], [], [], [], []
        s.tool_only = set()
        s.marker = work / "marker.txt"
        s.marker.touch()
        s.calls, s.results, s.verdicts, s.started = [], {}, {}, False
        Thread(target=s.serve_forever, daemon=True).start()
        log("loopback", server=port, relay=s.server_port)
        cmd = ["br", "launch", "dsh", "--yes", "--server", f"http://127.0.0.1:{s.server_port}",
               "--", "web", "--host", "127.0.0.1", "--port", "0", "--no-open"]
        cli = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
        try:
            for line in cli.stdout:
                if line.startswith("dsh web: http://127.0.0.1:"):
                    url = line.split(" ", 2)[2].strip()
                    break
                print(line, end="")
            else:
                raise RuntimeError(f"br launch dsh exited with {cli.wait()}")
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=chrome, env=dict(os.environ, TMPDIR=str(ROOT)),
                    args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
                page = browser.new_page(locale="en-US", viewport={"width": 1380, "height": 940})
                page.set_default_timeout(15000)
                try:
                    summary = exercise(page, url, work, s)
                    for rid in s.tool_only:
                        verdict_for(s, "responses/" + rid, expected=404)
                        assert all(n["request_id"] != rid for _, n in s.notices), rid
                    log("PASS", **summary)
                except Exception:
                    page.screenshot(path=ROOT / f"{s.capture}-incomplete.png")
                    log("INCOMPLETE", calls=len(s.calls), lookups=list(s.verdicts),
                        results=list(s.results), marker=s.marker.stat().st_size)
                    raise
                finally:
                    browser.close()
        finally:
            if cli.poll() is None:
                os.killpg(cli.pid, signal.SIGTERM)
                cli.wait()
            s.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="http://127.0.0.1:PORT")
    parser.add_argument("--timeout", default=300, type=int, help="seconds per model/approval wait")
    parser.add_argument("--plan", choices=("monitor", "active"), required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--allow-once", action="store_true", help="Allow the second command once (default rejects)")
    choice.add_argument("--reply", action="store_true", help="Deliver a flagged text response and display its notice")
    args = parser.parse_args()
    if args.reply and args.plan != "active":
        parser.error("--reply requires --plan active")
    target = urlsplit(args.server)
    if (target.scheme != "http" or target.hostname not in ("127.0.0.1", "localhost")
            or not target.port or target.path.rstrip("/") not in ("", "/v1")):
        parser.error("Expected a local HTTP server origin or /v1 URL with a port")
    with TemporaryDirectory(dir=ROOT) as folder:
        run(Path(folder), target.port, args)
