"""End-to-end tests against an in-process fake server. Run: python -m unittest discover tests"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import checks  # noqa: E402
import outline  # noqa: E402
import sources  # noqa: E402
from relay import validate_plan  # noqa: E402


class FakeLLM:
    """OpenAI-compatible server. reply(prompt) returns the text to send back."""

    def __init__(self, reply):
        self.prompts = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][1]["content"]
                outer.prompts.append(prompt)
                text = reply(prompt)
                usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4}
                if body.get("stream"):
                    event = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}], "usage": usage}
                    data, kind = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n", "text/event-stream"
                else:
                    data = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": usage})
                    kind = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(data.encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


NOTES_PLAN = {"contract": {}, "tasks": [
    {"id": "sum", "for_each": ["**/*.md"], "output_file": "summaries/{stem}.md", "worker": "cloud", "prompt": "Summarize."},
    {"id": "all", "depends_on": ["sum"], "output_file": "actions.md", "worker": "cloud", "prompt": "Combine."},
]}


class RelayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.notes = self.tmp / "notes"
        (self.notes / "sub").mkdir(parents=True)
        (self.notes / "a.md").write_text("SECRETWORD buy milk")
        (self.notes / "sub" / "b.md").write_text("\n".join(f"SECRETWORD line {i} " + "x" * 60 for i in range(150)))
        (self.notes / ".env").write_text("KEY=1")

    def serve(self, reply):
        srv = FakeLLM(reply)
        self.addCleanup(srv.close)
        return srv

    def run_relay(self, cloud, local, *args, out="out"):
        env = {**os.environ, "TESTKEY": "x", "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}
        return subprocess.run(
            [sys.executable, str(ROOT / "relay.py"), "--objective", "do it", "--output", str(self.tmp / out),
             "--cloud-url", cloud.url, "--cloud-key-env", "TESTKEY", "--local-api", local.url, "--no-keep-awake", *args],
            capture_output=True, text=True, env=env, cwd=self.tmp, timeout=60)

    def test_folder_job_keeps_contents_local(self):
        cloud = self.serve(lambda p: json.dumps(NOTES_PLAN))
        local = self.serve(lambda p: "SECRETWORD summary")
        r = self.run_relay(cloud, local, "--input", str(self.notes))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.tmp / "out"
        for name in ("summaries/a.md", "summaries/sub/b.md", "actions.md"):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(len(cloud.prompts), 1)  # the plan, nothing else
        self.assertNotIn("SECRETWORD", cloud.prompts[0])
        self.assertNotIn(".env", cloud.prompts[0])
        self.assertTrue(any("part 1 of" in p for p in local.prompts))  # long note was split
        combine = [p for p in local.prompts if "Target file: actions.md" in p][0]
        self.assertIn("summaries/a.md", combine)
        self.assertIn("summaries/sub/b.md", combine)

        calls = len(local.prompts)
        r = self.run_relay(cloud, local, "--input", str(self.notes), "--resume")
        self.assertEqual((r.returncode, len(local.prompts), len(cloud.prompts)), (0, calls, 1), r.stdout + r.stderr)

    def test_outline_shows_names_only(self):
        code = self.tmp / "code"
        code.mkdir()
        (code / "store.py").write_text('KEY = "SECRETWORD"\nclass Store:\n    """SECRETWORD"""\n'
                                       '    def load(self, path, key="SECRETWORD"):\n        return "SECRETWORD"\n')
        (code / "main.py").write_text("import store\ndef run(): pass\n")
        plan = {"tasks": [{"id": "d", "for_each": ["*.py"], "output_file": "{path}.md", "prompt": "Document."}]}
        cloud = self.serve(lambda p: json.dumps(plan))
        local = self.serve(lambda p: "docs")
        r = self.run_relay(cloud, local, "--input", str(code))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("def load(self, path, key)", cloud.prompts[0])
        self.assertNotIn("SECRETWORD", cloud.prompts[0])
        main = [p for p in local.prompts if "Target file: main.py.md" in p][0]
        self.assertIn("def load(self, path, key)", main)
        self.run_relay(cloud, local, "--input", str(code), "--no-outline", out="out2")
        self.assertNotIn("def load", cloud.prompts[1])

    def test_outline_other_languages(self):
        cases = {
            "a.js": ("export class A {}\nexport const go = async (x) => x;\nfunction f(a='s') {}", ["class A", "const go", "function f"]),
            "a.go": ("func (s *S) Run() {}\ntype S struct {}", ["func Run", "type S"]),
            "a.rs": ("pub fn go() {}\n  fn inner() {}", ["fn go", "  fn inner"]),
            "A.java": ("public class A {\n  public static void main(String[] a) {\n    return x(1);", ["class A", "  main()"]),
            "bad.py": ("def ok():\n  (", ["def ok"]),
            "n.md": ("# Title", []),
        }
        for name, (text, want) in cases.items():
            self.assertEqual(outline.symbols(name, text), want, name)
        self.assertIn("1 more code files", outline.render({"a.py": ["def a()"], "b.py": ["x" * 99]}, 50))

    def test_docs_must_cover_every_symbol(self):
        code = self.tmp / "code"
        code.mkdir()
        filler = "".join(f"    x = {i}  # {'y' * 60}\n" for i in range(100))
        (code / "utils.py").write_text(f"def first():\n{filler}\ndef second():\n    pass\ndef _hidden():\n    pass\n")
        plan = {"tasks": [
            {"id": "d", "for_each": ["*.py"], "output_file": "docs/{path}.md", "prompt": "Document.", "cover_symbols": True},
            {"id": "o", "depends_on": ["d"], "output_file": "docs/overview.md", "prompt": "Overview."}]}

        def reply(p):
            if "overview.md" in p.splitlines()[0]:
                return "See [utils](docs/utils.py.md) and [gone](nope.md)."
            return "first and second" if "Does not mention: second" in p else "first only"

        cloud, local = self.serve(lambda p: json.dumps(plan)), self.serve(reply)
        r = self.run_relay(cloud, local, "--input", str(code))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK FAILED utils.py.md: Does not mention: second\n", r.stdout)
        self.assertTrue(any("part 2 of" in p and "note on each of these: second." in p for p in local.prompts))
        overview = [p for p in local.prompts if "Target file: docs/overview.md" in p][0]
        self.assertIn("def second()", overview)
        self.assertEqual((self.tmp / "out/docs/overview.md").read_text().strip(), "See [utils](utils.py.md) and gone.")

    def test_links_left_alone_when_fine(self):
        outs = {"docs/a.md", "docs/b c.md", "r.md"}
        for text in ("[a](a.md#x)", "[w](https://x.y/a.md)", "[h](#top)", "![i](i.png)", "```\n[a](nope.md)\n```", "[b](b%20c.md)"):
            self.assertEqual(checks.fix_links(text, "docs/z.md", outs), text)
        self.assertEqual(checks.fix_links("[b](docs/b%20c.md#s)", "docs/z.md", outs), "[b](b%20c.md#s)")
        self.assertEqual(checks.fix_links("[a](a.md)", "r.md", outs), "[a](docs/a.md)")

    def test_failed_private_task_is_not_escalated(self):
        cloud = self.serve(lambda p: json.dumps(NOTES_PLAN))
        local = self.serve(lambda p: "")
        r = self.run_relay(cloud, local, "--input", str(self.notes))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(len(cloud.prompts), 1)

    def test_cloud_inputs_are_opt_in(self):
        cloud = self.serve(lambda p: json.dumps(NOTES_PLAN) if "JSON schema" in p else "cloud text")
        local = self.serve(lambda p: "local text")
        r = self.run_relay(cloud, local, "--input", str(self.notes), "--allow-cloud-inputs")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(any("SECRETWORD" in p for p in cloud.prompts))

    def test_job_without_input_escalates_and_replans(self):
        plans = iter(["not json", json.dumps({"tasks": [{"id": "1", "output_file": "a.json", "prompt": "x"}]})])
        cloud = self.serve(lambda p: next(plans) if "JSON schema" in p else '{"ok": 1}')
        local = self.serve(lambda p: "{broken")
        r = self.run_relay(cloud, local)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("rejected", cloud.prompts[1])
        self.assertEqual(json.loads((self.tmp / "out" / "a.json").read_text()), {"ok": 1})

    def test_review_edits_are_applied_or_reverted(self):
        plan = {"tasks": [{"id": "1", "output_file": "a.css", "prompt": "x"}, {"id": "2", "output_file": "b.json", "prompt": "x"}]}
        edit = "=== EDIT: {} ===\n<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE\n"
        review = edit.format("a.css", "a { top: 0; }", "a { top: 1px; }") + edit.format("b.json", "{}", "{broken")
        cloud = self.serve(lambda p: json.dumps(plan) if "JSON schema" in p else review)
        local = self.serve(lambda p: "{}" if "b.json" in p.splitlines()[0] else "a { top: 0; }")
        r = self.run_relay(cloud, local)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.tmp / "out" / "a.css").read_text().strip(), "a { top: 1px; }")
        self.assertEqual((self.tmp / "out" / "b.json").read_text().strip(), "{}")

    def test_plan_only_and_stop(self):
        cloud = self.serve(lambda p: json.dumps(NOTES_PLAN))
        local = self.serve(lambda p: "text")
        r = self.run_relay(cloud, local, "--input", str(self.notes), "--plan-only")
        self.assertEqual((r.returncode, len(local.prompts)), (0, 0), r.stdout + r.stderr)
        self.assertIn("actions.md (local)", r.stdout)  # planner said cloud, but it is built from private notes
        (self.tmp / "out" / "STOP").touch()
        r = self.run_relay(cloud, local, "--input", str(self.notes), "--resume")
        self.assertEqual((r.returncode, len(local.prompts)), (2, 0), r.stdout + r.stderr)

    def test_bad_plans_are_rejected(self):
        bad = [
            {"output_file": "../x"}, {"output_file": "C:/x"}, {"output_file": "."}, {"output_file": "plan.json"},
            {"output_file": "x.md", "for_each": ["*.md"]}, {"output_file": "x.md", "depends_on": ["nope"]},
        ]
        for task in bad:
            with self.assertRaises(ValueError, msg=str(task)):
                validate_plan({"tasks": [task]})
        for task in ({"output_file": "x.md", "inputs": ["../a"]}, {"output_file": "{path}", "for_each": ["*.zip"]}):
            plan = {"tasks": [task]}
            validate_plan(plan)
            with self.assertRaises(ValueError, msg=str(task)):
                sources.expand_plan(plan, ["a.md"])

    def test_name_clash_falls_back_to_full_path(self):
        plan = {"tasks": [{"id": "t", "for_each": ["*.md"], "output_file": "{name}"}]}
        validate_plan(plan)
        outs = [t["output_file"] for t in sources.expand_plan(plan, ["a/x.md", "b/x.md"])["tasks"]]
        self.assertEqual(outs, ["t/a/x.md.md", "t/b/x.md.md"])

    def test_chunks_lose_nothing(self):
        text = "short\n" + "y" * 1300 + "\nend\n"
        chunks = sources.chunk_text(text, 500)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(c) <= 500 for c in chunks))


if __name__ == "__main__":
    unittest.main()
