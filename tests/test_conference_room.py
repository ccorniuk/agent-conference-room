"""Unit and integration tests for Agent Conference Room (stdlib unittest)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import conference_room as cr  # noqa: E402
import server  # noqa: E402


class TestConferenceRoomEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        cr.init_workspace(self.base)
        self.config = cr.load_config(self.base)
        self.rooms_dir = cr.resolve_rooms_dir(self.base, self.config)
        self.agents = cr.load_agents(self.base)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_room_crud_and_slug_validation(self) -> None:
        room = cr.create_room(
            self.rooms_dir,
            title="Cache Debate",
            brief="Should we use SQLite WAL or Redis?",
            participants=[{"kind": "persona", "persona_id": "architect"}],
            agents=self.agents,
            config=self.config,
        )
        self.assertEqual(room["floor_state"], "closed")
        self.assertEqual(room["round_number"], 0)
        self.assertEqual(len(room["participants"]), 1)

        loaded = cr.get_room(self.rooms_dir, room["id"])
        self.assertEqual(loaded["title"], "Cache Debate")

        listed = cr.list_rooms(self.rooms_dir)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], room["id"])

        for bad_id in ("../escape", "UPPER", "a/b", "a..b", ""):
            with self.assertRaises(ValueError):
                cr.validate_room_id(bad_id)

    def test_participant_normalization_tokens_and_dedupe(self) -> None:
        room = cr.create_room(
            self.rooms_dir,
            title="Seats",
            brief="Test seat types",
            participants=[
                cr.parse_participant_token("architect", self.agents, self.config),
                cr.parse_participant_token("claude:claude-sonnet-4", self.agents, self.config),
                cr.parse_participant_token("manual:Cursor", self.agents, self.config),
                cr.parse_participant_token("architect", self.agents, self.config),  # duplicate
            ],
            agents=self.agents,
            config=self.config,
        )
        self.assertEqual(len(room["participants"]), 3)
        ids = [p["id"] for p in room["participants"]]
        self.assertIn("persona:architect", ids)
        self.assertIn("model:claude:claude-sonnet-4", ids)
        self.assertIn("manual:cursor", ids)

        updated = cr.remove_participant(self.rooms_dir, room["id"], "manual:cursor")
        self.assertEqual(len(updated["participants"]), 2)

    def test_provider_arg_builders_and_env_stripping(self) -> None:
        art = self.base / "arts"
        art.mkdir()
        rule = cr.build_rule("think")

        # Model omitted when blank
        c_think = cr.build_claude_args("claude", rule=rule, model="", profile="think")
        self.assertNotIn("--model", c_think)
        self.assertIn("--tools", c_think)
        self.assertIn("--output-format", c_think)
        self.assertNotIn("--safe-mode", c_think)

        # Model included when pinned, research tools enabled
        c_res = cr.build_claude_args("claude", rule=rule, model="my-model", profile="research")
        self.assertIn("--model", c_res)
        self.assertIn("WebSearch,WebFetch", c_res)

        # Produce requires artifacts_dir
        with self.assertRaises(ValueError):
            cr.build_claude_args("claude", rule=rule, profile="produce", artifacts_dir=None)
        c_prod = cr.build_claude_args("claude", rule=rule, profile="produce", artifacts_dir=art)
        self.assertIn("--add-dir", c_prod)

        # Codex args
        dest = self.base / "out.txt"
        x_think = cr.build_codex_args("codex", dest=dest, model="", profile="think")
        self.assertNotIn("-m", x_think)
        self.assertEqual(x_think[-1], "-")
        self.assertIn('web_search="disabled"', x_think)

        x_res = cr.build_codex_args("codex", dest=dest, model="gpt-test", profile="research")
        self.assertIn("-m", x_res)
        self.assertIn('web_search="live"', x_res)

        x_prod = cr.build_codex_args("codex", dest=dest, profile="produce", artifacts_dir=art)
        self.assertIn("workspace-write", x_prod)

        # Gemini args omit -m when blank
        self.assertEqual(cr.build_gemini_args("gemini", model=""), ["gemini"])
        self.assertEqual(cr.build_gemini_args("gemini", model="gemini-2.5-pro"), ["gemini", "-m", "gemini-2.5-pro"])

        # Grok args across profiles
        pf = self.base / "grok_prompt.txt"
        pf.write_text("hi", encoding="utf-8")
        g_think = cr.build_grok_args("grok.cmd", rule=rule, model="", profile="think", prompt_file=pf)
        self.assertNotIn("-m", g_think)
        self.assertIn("--prompt-file", g_think)
        self.assertIn("--disable-web-search", g_think)
        self.assertIn("--tools=", g_think)

        g_res = cr.build_grok_args("grok.cmd", rule=rule, model="grok-test", profile="research", prompt_file=pf)
        self.assertIn("-m", g_res)
        self.assertNotIn("--disable-web-search", g_res)
        self.assertIn("--disallowed-tools", g_res)

        with self.assertRaises(ValueError):
            cr.build_grok_args("grok.cmd", rule=rule, profile="produce", prompt_file=pf, artifacts_dir=None)
        g_prod = cr.build_grok_args("grok.cmd", rule=rule, profile="produce", prompt_file=pf, artifacts_dir=art)
        self.assertIn("--add-dir", g_prod)
        self.assertIn("acceptEdits", g_prod)

        # Env stripping toggle (includes XAI_API_KEY / GROK_API_KEY)
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "secret", "ANTHROPIC_API_KEY": "secret2", "XAI_API_KEY": "secret3", "GROK_API_KEY": "secret4", "KEEP_ME": "yes"}):
            stripped = cr.build_subprocess_env({**self.config, "strip_api_env": True})
            self.assertNotIn("OPENAI_API_KEY", stripped)
            self.assertNotIn("ANTHROPIC_API_KEY", stripped)
            self.assertNotIn("XAI_API_KEY", stripped)
            self.assertNotIn("GROK_API_KEY", stripped)
            self.assertEqual(stripped.get("KEEP_ME"), "yes")

            kept = cr.build_subprocess_env({**self.config, "strip_api_env": False})
            self.assertEqual(kept.get("OPENAI_API_KEY"), "secret")
            self.assertEqual(kept.get("XAI_API_KEY"), "secret3")

    def test_grok_provider_json_parsing(self) -> None:
        fake_payload = json.dumps({
            "is_error": False,
            "result": "Grok conference reply",
            "modelUsage": {"grok-4.7-build": {"outputTokens": 10}},
            "usage": {"input_tokens": 50, "output_tokens": 10},
        })
        with mock.patch.object(cr, "find_binary", return_value="grok.cmd"):
            with mock.patch.object(cr, "_run_subprocess", return_value="warning: noise\n" + fake_payload):
                res = cr.invoke_provider("grok", "Test prompt", config=self.config, profile="think")
                self.assertEqual(res["answer"], "Grok conference reply")
                self.assertEqual(res["model"], ["grok-4.7-build"])
                self.assertEqual(res["provider"], "grok")

    def test_parse_codex_jsonl(self) -> None:
        raw = "\n".join([
            "not json",
            json.dumps({"type": "meta", "model": "gpt-test-1"}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 120, "output_tokens": 45}}),
        ])
        models, usage = cr.parse_codex_jsonl(raw)
        self.assertEqual(models, ["gpt-test-1"])
        self.assertEqual(usage["output_tokens"], 45)

    def test_sliding_window_and_untrusted_framing(self) -> None:
        room = cr.create_room(self.rooms_dir, "Budget", "Core brief here", config=self.config)
        art_dir = self.rooms_dir / room["id"] / "artifacts"
        (art_dir / "notes.md").write_text("Artifact contents", encoding="utf-8")

        for i in range(6):
            cr.add_turn(
                self.rooms_dir,
                room["id"],
                speaker=f"agent{i}",
                text=(f"Turn {i} " + ("x" * 350)),
                model="mock",
            )
        loaded = cr.get_room(self.rooms_dir, room["id"])
        rendered = cr.render_thread_prompt(
            loaded,
            new_message="Focus now",
            max_context_chars=1300,
            artifacts_dir=art_dir,
        )
        self.assertIn("=== ORIGINAL BRIEF (VERBATIM) ===", rendered)
        self.assertIn("notes.md", rendered)
        self.assertIn("earlier turn(s) omitted to stay within context budget", rendered)
        self.assertIn("<<<TURN ", rendered)
        self.assertIn("<<<END_TURN>>>", rendered)
        self.assertIn("Turn 5", rendered)
        self.assertIn("=== CURRENT REQUEST ===", rendered)

    def test_sequential_round_and_anti_loop_on_error(self) -> None:
        room = cr.create_room(
            self.rooms_dir,
            "Sequential",
            "Debate monolith vs microservices",
            participants=[
                {"kind": "persona", "persona_id": "architect"},
                {"kind": "persona", "persona_id": "skeptic"},
                {"kind": "manual", "name": "Cursor"},
            ],
            agents=self.agents,
            config=self.config,
        )
        seen_prompts: list[str] = []

        def fake_ask(provider, prompt, **kwargs):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return {"answer": "FIRST_SPEAKER_VERBATIM_TOKEN", "model": [provider]}
            return {"answer": "Building on the monolith point.", "model": [provider]}

        mgr = cr.ConferenceRunManager()
        final = mgr.run_round_sync(
            self.rooms_dir,
            room["id"],
            mode="round",
            config=self.config,
            ask_fn=fake_ask,
        )
        # Manual seat skipped automatically -> exactly 2 calls
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("FIRST_SPEAKER_VERBATIM_TOKEN", seen_prompts[1])
        self.assertEqual(final["floor_state"], "closed")
        self.assertEqual(final["active_run"]["status"], "done")
        self.assertEqual(len(final["turns"]), 2)

        # Error still closes floor cleanly
        def boom_ask(provider, prompt, **kwargs):
            raise RuntimeError("boom")

        errored = mgr.run_round_sync(
            self.rooms_dir,
            room["id"],
            mode="round",
            config=self.config,
            ask_fn=boom_ask,
        )
        self.assertEqual(errored["floor_state"], "closed")
        self.assertEqual(errored["active_run"]["status"], "error")
        self.assertIn("boom", errored["active_run"]["error"])

    def test_a2a_convergence_and_validation(self) -> None:
        solo = cr.create_room(
            self.rooms_dir,
            "Solo",
            "Only one agent",
            participants=[{"kind": "persona", "persona_id": "architect"}],
            agents=self.agents,
            config=self.config,
        )
        mgr = cr.ConferenceRunManager()
        with self.assertRaises(ValueError):
            mgr.run_round_sync(self.rooms_dir, solo["id"], rounds=2, config=self.config, ask_fn=lambda *a, **k: {"answer": "ok"})
        with self.assertRaises(ValueError):
            mgr.run_round_sync(self.rooms_dir, solo["id"], rounds=99, config=self.config, ask_fn=lambda *a, **k: {"answer": "ok"})

        duo = cr.create_room(
            self.rooms_dir,
            "Duo",
            "Converge fast",
            participants=[
                {"kind": "persona", "persona_id": "architect"},
                {"kind": "persona", "persona_id": "skeptic"},
            ],
            agents=self.agents,
            config=self.config,
        )
        calls = {"n": 0}

        def converging_ask(provider, prompt, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                return {"answer": f"Round 1 argument {calls['n']}", "model": [provider]}
            return {"answer": "Agreed, no open disputes. [CONVERGED]", "model": [provider]}

        final = mgr.run_round_sync(
            self.rooms_dir,
            duo["id"],
            rounds=4,
            config=self.config,
            ask_fn=converging_ask,
        )
        self.assertEqual(calls["n"], 4)  # Stopped after round 2 of 4
        self.assertEqual(final["active_run"]["status"], "converged")
        self.assertEqual(final["floor_state"], "closed")

    def test_close_floor_cancels_mid_run(self) -> None:
        room = cr.create_room(
            self.rooms_dir,
            "CancelMe",
            "Stop after first speaker",
            participants=[
                {"kind": "persona", "persona_id": "architect"},
                {"kind": "persona", "persona_id": "skeptic"},
            ],
            agents=self.agents,
            config=self.config,
        )
        started_first = threading.Event()
        release_first = threading.Event()
        mgr = cr.ConferenceRunManager()
        call_count = {"n": 0}

        def slow_ask(provider, prompt, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                started_first.set()
                release_first.wait(timeout=3)
            return {"answer": f"Reply {call_count['n']}", "model": [provider]}

        mgr.start_round_async(self.rooms_dir, room["id"], config=self.config, ask_fn=slow_ask)
        self.assertTrue(started_first.wait(timeout=2))
        mgr.close_floor(self.rooms_dir, room["id"])
        release_first.set()

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with mgr._lock:
                worker = mgr._active_threads.get(room["id"])
            if worker is None:
                break
            time.sleep(0.05)
        cur = cr.get_room(self.rooms_dir, room["id"])
        self.assertEqual(cur["floor_state"], "closed")
        self.assertEqual(cur["active_run"]["status"], "cancelled")
        self.assertEqual(call_count["n"], 1)

    def test_custom_provider_execution(self) -> None:
        cfg = dict(self.config)
        cfg["custom_providers"] = {
            "echo-bot": {
                "command": [sys.executable, "-c", "import sys; data=sys.stdin.read(); print('ECHO:' + data[-40:])"],
                "input_mode": "stdin",
            }
        }
        res = cr.invoke_provider("echo-bot", "HELLO_CUSTOM_PROVIDER", config=cfg, profile="think", model="v1")
        self.assertTrue(res["answer"].startswith("ECHO:"))
        self.assertIn("HELLO_CUSTOM_PROVIDER", res["answer"])
        self.assertEqual(res["model"], ["v1"])

    def test_markdown_export(self) -> None:
        room = cr.create_room(
            self.rooms_dir,
            "Export Room",
            "Brief text",
            participants=[{"kind": "persona", "persona_id": "editor"}],
            agents=self.agents,
            config=self.config,
        )
        cr.post_message(self.rooms_dir, room["id"], "Please tighten this.", speaker="alice")
        exp = cr.export_markdown(self.rooms_dir, room["id"], write_file=True)
        self.assertTrue(Path(exp["path"]).is_file())
        self.assertIn("# Export Room", exp["markdown"])
        self.assertIn("Please tighten this.", exp["markdown"])


class TestCLISubprocess(unittest.TestCase):
    def test_cli_non_tty_stdin_and_standalone_serve_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = REPO_ROOT / "conference_room.py"

            def run_cli(*args: str, stdin_text: str | None = None, target: Path = script) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [sys.executable, str(target), "--dir", str(base), *args],
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                )

            r_init = run_cli("init")
            self.assertEqual(r_init.returncode, 0, r_init.stderr)

            r_doc = run_cli("doctor", "--json")
            self.assertEqual(r_doc.returncode, 0, r_doc.stderr)
            self.assertTrue(isinstance(json.loads(r_doc.stdout), list))

            r_new = run_cli("new", "--id", "cli-test", "--title", "CLI Test", "--seat", "architect", "--seat", "skeptic", stdin_text="Brief from stdin")
            self.assertEqual(r_new.returncode, 0, r_new.stderr)

            r_dry = run_cli("round", "cli-test", "--rounds", "2", "--dry-run", "--json")
            self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
            self.assertEqual(len(json.loads(r_dry.stdout)["steps"]), 4)

            r_say = run_cli("say", "cli-test", stdin_text="Moderator stdin note")
            self.assertEqual(r_say.returncode, 0, r_say.stderr)

            r_turn = run_cli("add-turn", "cli-test", "--speaker", "cursor", stdin_text="External reply")
            self.assertEqual(r_turn.returncode, 0, r_turn.stderr)

            r_exp = run_cli("export", "cli-test", "--stdout")
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)
            self.assertIn("Moderator stdin note", r_exp.stdout)
            self.assertIn("External reply", r_exp.stdout)

            # Single-file copy without server.py / ui.html prints clean guidance
            solo_dir = base / "solo"
            solo_dir.mkdir()
            solo_script = solo_dir / "conference_room.py"
            shutil.copy2(script, solo_script)
            r_srv = run_cli("serve", target=solo_script)
            self.assertEqual(r_srv.returncode, 2)
            self.assertIn("standalone single-file CLI script", r_srv.stderr)


class TestHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        cr.init_workspace(self.base)

        def fake_ask(provider, prompt, **kwargs):
            return {"answer": f"Mock reply from {provider}", "model": [provider]}

        self.httpd = server.make_server(self.base, host="127.0.0.1", port=0, ask_fn=fake_ask)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, str, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8"), dict(resp.headers)
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8"), dict(err.headers)

    def test_full_http_lifecycle(self) -> None:
        st, html, _ = self._req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("Conference Room", html)

        st, raw, _ = self._req("GET", "/api/meta")
        self.assertEqual(st, 200)
        meta = json.loads(raw)
        self.assertEqual(meta["user_name"], "moderator")
        self.assertGreaterEqual(len(meta["agents"]), 1)

        st, raw, _ = self._req("POST", "/api/rooms", {
            "id": "http-room",
            "title": "HTTP Room",
            "brief": "Debate via REST",
            "participants": [{"kind": "persona", "persona_id": "architect"}],
        })
        self.assertEqual(st, 201)

        st, raw, _ = self._req("POST", "/api/rooms/http-room/participants", {
            "participants": [{"kind": "persona", "persona_id": "skeptic"}],
        })
        self.assertEqual(st, 200)
        self.assertEqual(len(json.loads(raw)["room"]["participants"]), 2)

        st, raw, _ = self._req("POST", "/api/rooms/http-room/message", {"text": "Kick off"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["room"]["floor_state"], "open")

        st, raw, _ = self._req("POST", "/api/rooms/http-room/round", {"mode": "round", "rounds": 1})
        self.assertEqual(st, 200)

        deadline = time.monotonic() + 3
        room = {}
        while time.monotonic() < deadline:
            _, rraw, _ = self._req("GET", "/api/rooms/http-room")
            room = json.loads(rraw)["room"]
            if room["floor_state"] == "closed" and (room.get("active_run") or {}).get("status") != "running":
                break
            time.sleep(0.05)
        self.assertEqual(room["floor_state"], "closed")
        self.assertEqual(len(room["turns"]), 3)  # 1 moderator + 2 agents

        st, raw, _ = self._req("POST", "/api/rooms/http-room/turn", {
            "speaker": "Antigravity",
            "text": "Manual summary",
        })
        self.assertEqual(st, 200)
        self.assertEqual(len(json.loads(raw)["room"]["turns"]), 4)

        enc_pid = urllib.parse.quote("persona:skeptic", safe="")
        st, raw, _ = self._req("DELETE", f"/api/rooms/http-room/participants/{enc_pid}")
        self.assertEqual(st, 200)
        self.assertEqual(len(json.loads(raw)["room"]["participants"]), 1)

        st, raw, _ = self._req("POST", "/api/rooms/http-room/stop", {})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["room"]["floor_state"], "closed")

        st, md, headers = self._req("GET", "/api/rooms/http-room/export")
        self.assertEqual(st, 200)
        self.assertIn("text/markdown", headers.get("Content-Type", ""))
        self.assertIn("Manual summary", md)


if __name__ == "__main__":
    unittest.main()
