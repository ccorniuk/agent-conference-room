#!/usr/bin/env python3
"""Local HTTP server for the Multi-Agent Conference Room Whiteboard UI.

Zero external dependencies — Python 3.10+ stdlib only.
Serves `ui.html` and a small JSON REST API backed by `conference_room.py`.
"""
from __future__ import annotations

import argparse
import html
import importlib.resources
import json
import pathlib
import secrets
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
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _read_ui_text() -> str | None:
    """Read `ui.html` from the repo directory, falling back to packaged data."""
    if UI_FILE.is_file():
        return UI_FILE.read_text(encoding="utf-8")
    try:
        return importlib.resources.files("agent_conference_room").joinpath("ui.html").read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None


def _parse_host_header(raw_host: str) -> tuple[str, int | None] | None:
    """Parse an HTTP Host header into (lowercased_host_without_brackets, port_or_None)."""
    value = (raw_host or "").strip()
    if not value or any(ch in value for ch in " \t\r\n/\\@"):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        host = value[1:end].lower()
        rest = value[end + 1:]
        if not rest:
            return host, None
        if not rest.startswith(":") or not rest[1:].isdigit():
            return None
        return host, int(rest[1:])
    if ":" in value:
        host_part, port_part = value.rsplit(":", 1)
        if ":" in host_part or not port_part.isdigit():
            return None
        return host_part.lower(), int(port_part)
    return value.lower(), None


def _parse_int_field(
    body: dict[str, Any],
    key: str,
    default: int | None = None,
    *,
    min_value: int | None = None,
) -> int | None:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{key}' must be an integer")
    if min_value is not None and val < min_value:
        raise ValueError(f"'{key}' must be >= {min_value}, got {val}")
    return val


def _content_type_media(raw_ct: str) -> str:
    return (raw_ct or "").split(";", 1)[0].strip().lower()


def _inject_csrf_token(html_text: str, token: str) -> bytes:
    import re as _re

    meta_tag = f'<meta name="conference-token" content="{html.escape(token, quote=True)}" />'
    existing_re = _re.compile(r'<meta\s+name="conference-token"\s+content="[^"]*"\s*/?>')
    if existing_re.search(html_text):
        return existing_re.sub(meta_tag, html_text, count=1).encode("utf-8")
    if "</head>" in html_text:
        return html_text.replace("</head>", f"  {meta_tag}\n</head>", 1).encode("utf-8")
    return (meta_tag + "\n" + html_text).encode("utf-8")


def _make_handler(
    base_dir: pathlib.Path,
    *,
    rooms_dir_override: str | None = None,
    run_manager: cr.ConferenceRunManager,
    ask_fn: Callable[..., dict[str, Any]] | None = None,
    csrf_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    server_csrf_token = csrf_token or secrets.token_urlsafe(32)

    class ConferenceHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet default stderr request spam during normal use and unit tests.
            return

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")

        def _allowed_hosts_and_origins(self) -> tuple[set[str], set[str], int]:
            bound_host, bound_port = self.server.server_address[:2]
            hosts = set(_LOOPBACK_HOSTS)
            bh = str(bound_host or "").strip("[]").lower()
            if bh and bh not in ("0.0.0.0", "::"):
                hosts.add(bh)
            origins: set[str] = set()
            for h in hosts:
                fmt_h = f"[{h}]" if ":" in h else h
                origins.add(f"http://{fmt_h}:{bound_port}")
                if bound_port == 80:
                    origins.add(f"http://{fmt_h}")
            return hosts, origins, int(bound_port)

        def _validate_request_security(self, *, mutating: bool = False) -> bool:
            """Validate Host, Origin, Sec-Fetch-Site, CSRF token, and Content-Type.

            Non-browser local API clients (e.g., curl / Python scripts) may omit
            Origin, Sec-Fetch-Site, and X-Conference-Token when Host matches this
            localhost server and Content-Type is application/json (or empty body on
            /stop and DELETE). Browsers always attach Origin on cross-origin mutating
            requests and block non-simple application/json via CORS preflight.
            """
            allowed_hosts, allowed_origins, bound_port = self._allowed_hosts_and_origins()

            raw_host = self.headers.get("Host")
            parsed_host = _parse_host_header(raw_host or "")
            if not parsed_host:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Disallowed or missing Host header"})
                return False
            req_host, req_port = parsed_host
            if req_host not in allowed_hosts:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Disallowed Host header"})
                return False
            if req_port is not None and req_port != bound_port:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Disallowed Host port"})
                return False
            if req_port is None and bound_port != 80:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Host header must include server port"})
                return False

            if not mutating:
                return True

            if "Origin" in self.headers:
                origin = (self.headers.get("Origin") or "").strip().lower()
                if origin not in allowed_origins:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Disallowed Origin header"})
                    return False

            if "Sec-Fetch-Site" in self.headers:
                sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sfs not in ("same-origin", "none"):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Disallowed Sec-Fetch-Site header"})
                    return False

            if "X-Conference-Token" in self.headers:
                provided = (self.headers.get("X-Conference-Token") or "").strip()
                if not provided or not secrets.compare_digest(provided, server_csrf_token):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid X-Conference-Token"})
                    return False

            raw_len = (self.headers.get("Content-Length") or "0").strip()
            try:
                content_len = int(raw_len)
            except ValueError:
                content_len = -1
            raw_ct = self.headers.get("Content-Type")
            media = _content_type_media(raw_ct or "")
            if raw_ct is not None and media != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "Content-Type must be application/json"},
                )
                return False
            if content_len > 0 and media != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "Content-Type must be application/json"},
                )
                return False
            return True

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
            self._security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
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
            if not self._validate_request_security(mutating=False):
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html", "/ui.html"):
                    ui_text = _read_ui_text()
                    if ui_text is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "ui.html not found"})
                        return
                    html_bytes = _inject_csrf_token(ui_text, server_csrf_token)
                    self._send_bytes(
                        HTTPStatus.OK,
                        html_bytes,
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
                        tid = cr.validate_room_id(parts[0])
                        fmt = (qs.get("format") or ["md"])[0].lower()
                        exp = cr.export_markdown(rdir, tid, write_file=False)
                        if fmt == "json":
                            self._send_json(HTTPStatus.OK, exp)
                        else:
                            fname = f"{tid}-transcript.md"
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
            if not self._validate_request_security(mutating=True):
                return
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
                            run_after = bool(body.get("run_round"))
                            mode = "round"
                            rounds = 1
                            prompt = ""
                            wait_s = None
                            if run_after:
                                mode = str(body.get("mode") or "round").strip().lower()
                                rounds = _parse_int_field(body, "rounds", 1, min_value=1)
                                prompt = str(body.get("prompt") or "").strip()
                                wait_s = _parse_int_field(body, "wait_s", None, min_value=1)
                                if run_manager.is_running(tid):
                                    raise RuntimeError("Round already running for this room")
                                cr.plan_round(rdir, tid, mode=mode, target_id=target_id, rounds=rounds, config=cfg)
                            room = cr.post_message(rdir, tid, text, target_id=target_id, speaker=speaker)
                            if run_after:
                                room = run_manager.start_round_async(
                                    rdir,
                                    tid,
                                    mode=mode,
                                    target_id=target_id,
                                    prompt=prompt,
                                    config=cfg,
                                    ask_fn=ask_fn,
                                    wait_s=wait_s,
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
                            rounds = _parse_int_field(body, "rounds", 1, min_value=1)
                            wait_s = _parse_int_field(body, "wait_s", None, min_value=1)
                            room = run_manager.start_round_async(
                                rdir,
                                tid,
                                mode=mode,
                                target_id=target_id,
                                prompt=prompt,
                                config=cfg,
                                ask_fn=ask_fn,
                                wait_s=wait_s,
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
            if not self._validate_request_security(mutating=True):
                return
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

        def do_PUT(self) -> None:  # noqa: N802
            if not self._validate_request_security(mutating=True):
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {urllib.parse.urlsplit(self.path).path}"})

        def do_PATCH(self) -> None:  # noqa: N802
            if not self._validate_request_security(mutating=True):
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {urllib.parse.urlsplit(self.path).path}"})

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
    csrf_token = secrets.token_urlsafe(32)
    handler = _make_handler(
        root,
        rooms_dir_override=rooms_dir_override,
        run_manager=run_mgr,
        ask_fn=ask_fn,
        csrf_token=csrf_token,
    )
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.csrf_token = csrf_token  # type: ignore[attr-defined]
    return httpd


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
