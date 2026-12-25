# Agent Conference Room

A local, zero-dependency multi-agent conference room built on Python 3.10+ stdlib. Seat different CLI models or custom personas around one shared, verbatim transcript — with human-gated floor controls, bounded back-and-forth (A2A) loops, and least-privilege capability profiles.

No Docker. No database. Zero third-party dependencies — run directly or install with `pip`.

## Three Ways to Run It

### 1. Single-File CLI (Drop-in script)

If you only want the terminal workflow, grab **just `conference_room.py`**. It has zero required sibling files.

```bash
curl -O https://raw.githubusercontent.com/ccorniuk/agent-conference-room/main/conference_room.py
python conference_room.py init
python conference_room.py doctor
```

### 2. Full Repo + Local Web Whiteboard UI

If you want a dark local browser whiteboard with room history, participant chips, live progress polling, a Stop / Close Floor button, and one-click Markdown export:

```bash
git clone https://github.com/ccorniuk/agent-conference-room.git
cd agent-conference-room
python conference_room.py init
python conference_room.py serve
```

That opens `http://127.0.0.1:8787` (pass `--no-browser` or `--port 9000` to customize).

### 3. Install with `pip` (from GitHub)

```bash
pip install git+https://github.com/ccorniuk/agent-conference-room.git
conference-room init
conference-room serve
```

Also installs the `agent-conference-room` command alias.

## Supported Providers

| Provider | How it runs | Notes |
| --- | --- | --- |
| `claude` | `claude -p --output-format json` | Uses Claude Code CLI (`claude`). Model omitted by default so your CLI default applies. |
| `codex` | `codex exec --ephemeral --json -o ... -` | Uses Codex CLI (`codex`). Read-only sandbox for `think`/`research`; scoped `workspace-write` for `produce`. |
| `grok` | `grok --prompt-file ... --output-format json` | Uses official Grok CLI (`@xai-official/grok` + `grok login`). Strips `XAI_API_KEY` / `GROK_API_KEY` by default so subscription auth is used; `--tools=` for `think`. |
| `gemini` | `gemini` (prompt over stdin) | Avoids OS command-line length limits on Windows. |
| Custom CLI | Configured in `config.json` (`custom_providers`) | Example: Ollama, local wrapper scripts, or any CLI that reads stdin and writes stdout. Never uses `shell=True`. |
| `manual` | Paste-in turns via UI drawer or `add-turn` | Seat Cursor, Antigravity, web chats, or teammates in the same transcript without an API bridge. |

> **Subscription-safe default:** `strip_api_env` defaults to `true`, which removes `OPENAI_*`, `ANTHROPIC_*`, `CODEX_API_KEY`, and similar variables from CLI subprocesses so subscription-authenticated CLIs do not silently bill API keys. Set `"strip_api_env": false` in `config.json` if you intentionally authenticate via API keys.

## Quickstart (CLI)

```bash
# 1. Create starter config.json, agents.json, and rooms/
python conference_room.py init

# 2. Check which CLI providers are on PATH
python conference_room.py doctor

# 3. Open a room with two personas (or raw providers like claude, codex:gpt-5, manual:Cursor)
python conference_room.py new \
  --title "Cache Strategy" \
  --brief "Should we use Redis or SQLite WAL for a single-node app doing 50 writes/sec?" \
  --seat architect \
  --seat skeptic

# 4. Preview the turn plan without spending tokens
python conference_room.py round <room-id> --rounds 2 --dry-run

# 5. Run a single sequential round (or up to N bounded A2A rounds)
python conference_room.py round <room-id>
python conference_room.py round <room-id> --rounds 3

# 6. Jump in as moderator or paste an external reply (argument or piped stdin)
echo "Assume we want zero extra ops containers." | python conference_room.py say <room-id>
echo "External note here." | python conference_room.py add-turn <room-id> --speaker cursor

# 7. Export the full transcript to Markdown
python conference_room.py export <room-id>
```

## Configuration

Running `python conference_room.py init` creates `config.json` and `agents.json` in the current directory (both gitignored so your personal setup stays local).

- **`config.json`** — see `config.example.json`:
  - `user_name` (env: `CONF_ROOM_USER`): speaker label for moderator notes.
  - `rooms_dir` (env: `CONF_ROOM_DIR`): where room folders (`<id>/thread.json` + `artifacts/`) live.
  - `strip_api_env`: strip API key env vars from provider subprocesses (`true` by default).
  - `max_a2a_rounds`: hard upper bound on back-and-forth turns per click/command (default `5`, max `10`).
  - `max_context_chars`: sliding-window transcript budget sent per turn (default `16000`).
  - `default_models`: leave empty strings to use each CLI's own default model, or pin specific model IDs.
  - `custom_providers`: map a provider name to `{"command": [...], "input_mode": "stdin" | "arg"}`. Supported placeholders: `{model}`, `{artifacts_dir}`, `{system}`, `{prompt}`.
- **`agents.json`** — see `agents.example.json`:
  - Define personas with `id`, `name`, `role`, `provider`, optional `model`, `profile` (`think` / `research` / `produce`), `system_prompt`, and optional `prompt_file` (resolved relative to your config directory; path traversal rejected).

## Why It's Built This Way

1. **Human-gated floor (anti-loop invariant):** Every round or bounded A2A loop ends with `floor_state = "closed"`, even if a provider errors or you cancel mid-round. Agents never trigger each other indefinitely.
2. **Bounded A2A with early convergence:** Multi-round loops require at least two automated participants, cap out at `max_a2a_rounds`, and stop early once every speaker ends a round (round 2+) with `[CONVERGED]`.
3. **Verbatim transcript + prompt-injection framing:** Every turn is stored atomically in `thread.json` with a SHA-256 hash and wrapped in `<<<TURN ...>>>` / `<<<END_TURN>>>` markers tagged strictly as untrusted data.
4. **Least-privilege capability profiles:**
   - `think` — no tools, read-only sandbox, text reasoning only.
   - `research` — read-only web search/fetch (no shell or file edits).
   - `produce` — file reads/writes scoped strictly to `<room>/artifacts/`.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
