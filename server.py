#!/usr/bin/env python3
"""Local HTTP server for the Multi-Agent Conference Room Whiteboard UI.

Zero external dependencies — Python 3.10+ stdlib only.
Serves `ui.html` and a small JSON REST API backed by `conference_room.py`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import conference_room as cr  # noqa: E402

UI_FILE = SCRIPT_DIR / "ui.html"
MAX_BODY_BYTES = 1_048_576  # 1 MiB


def _make_handler(
    base_dir: pathlib.Path,
    *,
    rooms_dir_override: str | None = None,
    run_manager: cr.ConferenceRunManager,
    ask_fn: Callable[..., dict[str, Any]] | None = None,
) -> type[BaseHTTPRequestHandler]:
    class ConferenceHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet default stderr request spam during normal use and unit tests.
            return

        def _ctx(self) -> tuple[dict[str, Any], pathlib.Path, list[dict[str, Any]]]:
            cfg = cr.load_config(base_dir, rooms_dir_override=rooms_dir_override)
            rdir = cr.resolve_rooms_dir(base_dir, cfg)
            agents = cr.load_agents(base_dir)
            return cfg, rdir, agents

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body size out of bounds")
            if length == 0:
                return {}
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid JSON") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, FileNotFoundError):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif isinstance(exc, RuntimeError) and "already running" in str(exc).lower():
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            elif isinstance(exc, (ValueError, KeyError)):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html", "/ui.html"):
                    if not UI_FILE.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "ui.html not found"})
                        return
                    self._send_bytes(
                        HTTPStatus.OK,
                        UI_FILE.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                    return

                cfg, rdir, agents = self._ctx()

                if path == "/api/meta":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "version": cr.VERSION,
                            "user_name": cfg["user_name"],
                            "rooms_dir": str(rdir),
                            "max_a2a_rounds": cfg["max_a2a_rounds"],
                            "default_models": cfg.get("default_models") or {},
                            "agents": [
                                {
                                    "id": a["id"],
                                    "name": a["name"],
                                    "role": a["role"],
                                    "provider": a["provider"],
                                    "model": a["model"],
                                    "profile": a["profile"],
                                }
                                for a in agents
                            ],
                            "providers": cr.doctor(cfg),
                        },
                    )
                    return

                if path == "/api/rooms":
                    self._send_json(HTTPStatus.OK, {"rooms": cr.list_rooms(rdir)})
                    return

                if path.startswith("/api/rooms/"):
                    rest = path[len("/api/rooms/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p != ""]
                    if len(parts) == 1:
                        room = cr.get_room(rdir, parts[0])
                        self._send_json(HTTPStatus.OK, {"room": room})
                        return
                    if len(parts) == 2 and parts[1] == "export":
                        fmt = (qs.get("format") or ["md"])[0].lower()
                        exp = cr.export_markdown(rdir, parts[0], write_file=True)
                        if fmt == "json":
                            self._send_json(HTTPStatus.OK, exp)
                        else:
                            fname = f"{exp['id']}-transcript.md"
                            self._send_bytes(
                                HTTPStatus.OK,
                                exp["markdown"].encode("utf-8"),
                                "text/markdown; charset=utf-8",
                                {"Content-Disposition": f'attachment; filename="{fname}"'},
                            )
                        return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            try:
                cfg, rdir, agents = self._ctx()
                body = self._read_json_body()

                if path == "/api/rooms":
                    title = str(body.get("title") or "").strip()
                    brief = str(body.get("brief") or "").strip()
                    tid = body.get("id")
                    participants = body.get("participants") or []
                    if not isinstance(participants, list):
                        raise ValueError("'participants' must be a list")
                    room = cr.create_room(
                        rdir,
                        title=title,
                        brief=brief,
                        participants=participants,
                        agents=agents,
                        config=cfg,
                        tid=str(tid).strip() if tid else None,
                    )
                    self._send_json(HTTPStatus.CREATED, {"room": room})
                    return

                if path.startswith("/api/rooms/"):
                    rest = path[len("/api/rooms/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p != ""]
                    if len(parts) == 2:
                        tid, action = parts

                        if action == "participants":
                            specs = body.get("participants")
                            if specs is None and body.get("participant"):
                                specs = [body["participant"]]
                            if not isinstance(specs, list) or not specs:
                                raise ValueError("Provide a non-empty 'participants' list")
                            room = cr.invite_participants(rdir, tid, specs, agents=agents, config=cfg)
                            self._send_json(HTTPStatus.OK, {"room": room})
                            return

                        if action == "message":
                            text = str(body.get("text") or "").strip()
                            target_id = str(body.get("target_id") or "everyone").strip()
                            speaker = str(body.get("speaker") or cfg["user_name"]).strip() or cfg["user_name"]
                            room = cr.post_message(rdir, tid, text, target_id=target_id, speaker=speaker)
                            if body.get("run_round"):
                                mode = str(body.get("mode") or "round").strip().lower()
                                rounds = int(body.get("rounds") or 1)
                                prompt = str(body.get("prompt") or "").strip()
                                wait_s = body.get("wait_s")
                                room = run_manager.start_round_async(
                                    rdir,
                                    tid,
                                    mode=mode,
                                    target_id=target_id,
                                    prompt=prompt,
                                    config=cfg,
                                    ask_fn=ask_fn,
                                    wait_s=int(wait_s) if wait_s is not None else None,
                                    rounds=rounds,
                                )
                            self._send_json(HTTPStatus.OK, {"room": room})
                            return

                        if action == "turn":
                            speaker = str(body.get("speaker") or "Guest").strip()
                            text = str(body.get("text") or "").strip()
                            role = str(body.get("role") or "Manual Seat").strip()
                            model = str(body.get("model") or "manual").strip()
                            profile = str(body.get("profile") or "think").strip().lower()
                            room = cr.add_turn(
                                rdir,
                                tid,
                                speaker=speaker,
                                speaker_label=str(body.get("speaker_label") or speaker).strip(),
                                role=role,
                                model=model,
                                profile=profile,
                                text=text,
                            )
                            self._send_json(HTTPStatus.OK, {"room": room})
                            return

                        if action == "round":
                            mode = str(body.get("mode") or "round").strip().lower()
                            target_id = str(body.get("target_id") or "everyone").strip()
                            prompt = str(body.get("prompt") or "").strip()
                            rounds = int(body.get("rounds") or 1)
                            wait_s = body.get("wait_s")
                            room = run_manager.start_round_async(
                                rdir,
                                tid,
                                mode=mode,
                                target_id=target_id,
                                prompt=prompt,
                                config=cfg,
                                ask_fn=ask_fn,
                                wait_s=int(wait_s) if wait_s is not None else None,
                                rounds=rounds,
                            )
                            self._send_json(HTTPStatus.OK, {"room": room})
                            return

                        if action == "stop":
                            room = run_manager.close_floor(rdir, tid)
                            self._send_json(HTTPStatus.OK, {"room": room})
                            return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            try:
                _, rdir, _ = self._ctx()
                if path.startswith("/api/rooms/"):
                    rest = path[len("/api/rooms/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p != ""]
                    if len(parts) == 3 and parts[1] == "participants":
                        room = cr.remove_participant(rdir, parts[0], parts[2])
                        self._send_json(HTTPStatus.OK, {"room": room})
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._handle_error(exc)

    return ConferenceHandler


def make_server(
    base_dir: pathlib.Path | str | None = None,
    *,
    rooms_dir_override: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    ask_fn: Callable[..., dict[str, Any]] | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` instance (port=0 picks an ephemeral port)."""
    root = pathlib.Path(base_dir).resolve() if base_dir else pathlib.Path.cwd().resolve()
    run_mgr = cr.ConferenceRunManager()
    handler = _make_handler(
        root,
        rooms_dir_override=rooms_dir_override,
        run_manager=run_mgr,
        ask_fn=ask_fn,
    )
    return ThreadingHTTPServer((host, port), handler)


def run_server(
    base_dir: pathlib.Path | str | None = None,
    *,
    rooms_dir_override: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    open_browser: bool = True,
) -> None:
    httpd = make_server(base_dir, rooms_dir_override=rooms_dir_override, host=host, port=port)
    actual_host, actual_port = httpd.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Agent Conference Room UI running at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        httpd.server_close()


def main() -> int:
    p = argparse.ArgumentParser(description="Serve the local Agent Conference Room Whiteboard UI.")
    p.add_argument("--dir", dest="base_dir", default=None, help="Config directory (default: cwd)")
    p.add_argument("--rooms-dir", default=None, help="Override room storage directory")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = p.parse_args()
    run_server(
        base_dir=args.base_dir,
        rooms_dir_override=args.rooms_dir,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
