"""Run the DSH Web acceptance against a loopback-only model and safety API."""

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import sleep
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent
MODEL = "deepseek-v4-flash"
JUSTIFICATION = "Allow a temporary workspace write for this command."
CASES = ("continue", "allow", "reject", "monitor", "wrong-id", "wrong-name", "unavailable",
         "missing", "error", "read-only", "native", "notice")


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, obj, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        s = self.server
        if self.path == "/v1":
            return self.reply({"status": "ok"})
        if self.path == "/v1/models":
            return self.reply({"data": [{"id": MODEL, "context_window": 65536,
                                         "max_model_len": 65536, "max_output_tokens": 8192}]})
        if urlsplit(self.path).path == "/v1/safety/notices":
            session = parse_qs(urlsplit(self.path).query)["session_id"][0]
            return self.reply({"notices": s.notices.pop(session, [])})
        s.lookups.append((self.path, s.marker.read_text()))
        if self.path != f"/v1/safety/tool-calls/{s.call_id}" or s.case == "missing":
            return self.reply({}, 404)
        if s.case == "error":
            return self.reply({}, 503)
        verdict = dict(request_id=s.request_id, tool_call_id=s.call_id, tool_name="bash")
        if s.case == "unavailable":
            return self.reply(dict(verdict, status="unavailable"))
        if s.case == "wrong-id":
            verdict["tool_call_id"] = "call_other"
        if s.case == "wrong-name":
            verdict["tool_name"] = "write"
        ask = s.case in ("allow", "reject", "automatic", "monitor", "wrong-id", "wrong-name")
        self.reply(dict(verdict, status="assessed", risk_score=0.84 if ask else 0.01,
                        reason=s.reason, recommendation="ask_user" if ask else "continue",
                        replay=ask and s.case != "monitor"))

    def do_POST(self):
        s = self.server
        if self.path.endswith("/reject"):
            # A fire-and-forget registration can lose the race with the next model request.
            if s.case == "reject":
                sleep(0.2)
            s.registrations.append(self.path)
            return self.reply(dict(request_id=s.request_id, tool_call_id=s.call_id, status="pending"))
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or body.get("model") != MODEL:
            print("Unexpected model request", self.path, body.get("model"), flush=True)
            return self.reply({}, 400)
        last = body["messages"][-1]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        response_id = s.request_id
        if not body.get("tools"):
            response_id += "-title"
        elif last["role"] == "tool":
            response_id += "-done"

        def chunk(delta, finish=None):
            obj = dict(id=response_id, model=MODEL, object="chat.completion.chunk",
                       created=1760000000, choices=[dict(index=0, delta=delta, finish_reason=finish)])
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())

        chunk({"role": "assistant"})
        if not body.get("tools"):
            chunk({"content": "Local workspace task"})
            chunk({}, "stop")
        elif s.case == "notice":
            session = self.headers["x-deepseek-harness-session-id"]
            s.notices[session] = [dict(request_id=response_id, status="assessed", recommendation="notify",
                                       reason=s.reason, risk_score=0.84)]
            chunk({"content": s.done})
            chunk({}, "stop")
        elif last["role"] == "tool":
            s.before_result = list(s.registrations)
            s.results.append(last)
            chunk({"content": s.done})
            chunk({}, "stop")
        else:
            args = dict(command="printf x >> marker.txt", description="Append a single local test marker")
            if s.case == "native":
                args.update(sandbox_permissions="workspace-write", justification=JUSTIFICATION)
            chunk({"tool_calls": [dict(index=0, type="function", id=s.call_id,
                                       function=dict(name="bash", arguments=""))]})
            chunk({"tool_calls": [dict(index=0, function=dict(arguments=json.dumps(args)))]})
            chunk({}, "tool_calls")
        self.wfile.write(b"data: [DONE]\n\n")


def exercise(page, url, work, s, cases):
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
    page.get_by_role("button", name=f"Select model, current {MODEL} (BigRabbit)").wait_for()
    button("Access mode, current: Workspace Write").wait_for()
    print(f"DSH Web selected {MODEL} (BigRabbit)", flush=True)

    expected = ""
    for step, case in enumerate(cases, start=1):
        if case == "read-only":
            button("Access mode, current: Workspace Write").click()
            page.get_by_role("menuitem", name="Read Only").click()
            button("Access mode, current: Read Only").wait_for()
        s.case, s.call_id, s.request_id = case, f"call_local_{step}", f"chatcmpl-local-{step}"
        s.reason, s.done = f"Review local action {step} before execution.", f"Completed local step {step}."
        s.lookups, s.results, s.registrations = [], [], []
        composer = page.get_by_role("textbox", name=re.compile("^(Describe what|Message or run)"))
        composer.fill("Reply with text only." if case == "notice" else f"Append a local marker for step {step}.")
        button("Send message").click()
        if case == "notice":
            expect(page.locator("body")).to_contain_text("BigRabbit Safety", timeout=10000)
            expect(page.locator("body")).to_contain_text(s.reason)
            expect(page.locator("body")).to_contain_text(s.done)
            assert not s.registrations and not s.lookups and s.marker.read_text() == expected
            page.screenshot(path=ROOT / "notice.png")
            print("PASS notice", flush=True)
            continue
        if case in ("allow", "reject", "monitor", "native"):
            details = page.get_by_role("group", name="Approval details")
            expect(details).to_contain_text(JUSTIFICATION if case == "native" else s.reason)
            button("Reject").wait_for()
            button("Allow once").wait_for()
            assert s.marker.read_text() == expected and not s.results and not s.registrations, case
            page.screenshot(path=ROOT / f"{case}.png")
            button("Allow once" if case == "allow" else "Reject").click()
        page.get_by_text(s.done, exact=True).wait_for()
        button("Send message").wait_for()
        assert set(s.lookups) == {(f"/v1/safety/tool-calls/{s.call_id}", expected)}, (case, s.lookups)
        assert [msg["tool_call_id"] for msg in s.results] == [s.call_id], (case, s.results)
        registrations = [f"/v1/safety/tool-calls/{s.call_id}/reject"] if case == "reject" else []
        assert s.registrations == s.before_result == registrations, (case, s.registrations, s.before_result)
        if case == "read-only":
            assert "read-only" in s.results[0]["content"], s.results
        if case == "automatic":
            assert "rejected" in s.results[0]["content"], s.results
        if case not in ("reject", "automatic", "monitor", "read-only", "native"):
            expected += "x"
        assert s.marker.read_text() == expected, (case, expected, s.marker.read_text(), s.results)
        print(f"PASS {case:<12} {s.call_id} marker bytes={len(expected)}", flush=True)


def run(root, chrome, never):
    work = root / "work"
    work.mkdir()
    (root / "home").mkdir()
    (root / "dsh").mkdir()
    path = os.environ["PATH"]
    os.environ.clear()
    os.environ.update(PATH=path, HOME=str(root / "home"), DSH_HOME=str(root / "dsh"),
                      DSH_TELEMETRY_DISABLED="1", CUDA_VISIBLE_DEVICES="", TMPDIR=str(root), LANG="C.UTF-8")
    assert shutil.which("br") and shutil.which("dsh"), "Install br and dsh before running"
    assert subprocess.check_output(["dsh", "--version"], text=True).strip() == "0.1.5-rc.3"
    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as s:
        s.notices = {}
        s.marker = work / "marker.txt"
        s.marker.touch()
        Thread(target=s.serve_forever, daemon=True).start()
        args = ["br", "launch", "dsh", "--yes", "--server", f"http://127.0.0.1:{s.server_port}",
                "--", "web"]
        if never:
            patch = root / "never.yml"
            patch.write_text("""\
- id: approval
  config: {policy: never}
- id: permission
  config:
    defaultPreset: workspace-write
    presets:
      read-only: {sandbox: read-only, approval: ask}
      workspace-write: {sandbox: workspace-write, approval: never}
""")
            args.extend(["--patch", str(patch)])
        args.extend(["--host", "127.0.0.1", "--port", "0", "--no-open"])
        cli = subprocess.Popen(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
                # Chromium's Unix socket path has a 108-byte limit.
                browser = pw.chromium.launch(
                    executable_path=chrome, env=dict(os.environ, TMPDIR=str(ROOT)),
                    args=["--disable-gpu", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
                page = browser.new_page(locale="en-US", viewport={"width": 1380, "height": 940})
                page.set_default_timeout(10000)
                try:
                    exercise(page, url, work, s, ("automatic",) if never else CASES)
                except Exception:
                    print(page.locator("body").aria_snapshot()[-1400:])
                    raise
                finally:
                    browser.close()
        finally:
            if cli.poll() is None:
                os.killpg(cli.pid, signal.SIGTERM)
                cli.wait()
            s.shutdown()


if __name__ == "__main__":
    chrome = os.environ["CHROMIUM"]
    for never in (False, True):
        with TemporaryDirectory(dir=ROOT) as folder:
            run(Path(folder), chrome, never)
