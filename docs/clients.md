# Add AI lip reading to Claude Code, Codex, Cursor and more

Install once, then connect as many apps as you like.

```bash
uv tool install "lipreading-mcp[reader] @ git+https://github.com/OLLAMA123/LipSync"
```

```bash
lipreading-mcp setup
```

```bash
lipreading-mcp doctor
```

`setup` downloads two lip-reading networks (3.4 GB, once). Add `--networks 4` for all four (6.4 GB). `doctor` says what is still missing. Restart the app after connecting it.

| App | Connect it with | Where the setting ends up |
| --- | --- | --- |
| [Claude Code](#claude-code) | `lipreading-mcp install claude` | your user settings |
| [Codex](#codex) | `lipreading-mcp install codex` | `~/.codex/config.toml` |
| [Claude Desktop](#claude-desktop) | `lipreading-mcp install claude-desktop` | `claude_desktop_config.json` |
| [Cursor](#cursor-and-windsurf) | `lipreading-mcp install cursor` | `~/.cursor/mcp.json` |
| [Windsurf](#cursor-and-windsurf) | `lipreading-mcp install windsurf` | `~/.codeium/windsurf/mcp_config.json` |
| [Gemini CLI](#gemini-cli) | `lipreading-mcp install gemini` | your user settings |
| [VS Code](#vs-code) | `lipreading-mcp install vscode` | your user settings |
| [Anything else](#any-other-mcp-client) | `lipreading-mcp install` prints the JSON | |

## Claude Code

`install claude` runs `claude mcp add` for you. Check it with `/mcp`.

There is also a plugin, which adds a skill that teaches Claude the workflow:

```text
/plugin install lipreading --marketplace OLLAMA123/LipSync
```

Use the plugin or `install claude`, not both, or the tools show up twice.

## Codex

`install codex` runs `codex mcp add`. By hand, in `~/.codex/config.toml`:

```toml
[mcp_servers.lipreading]
command = "lipreading-mcp"
```

Codex stops a tool call after 60 seconds by default. LipSync returns after 45 at most and carries on in the background, so nothing needs changing.

## Claude Desktop

`install claude-desktop` edits the config file and keeps a backup next to it. Give Claude the full path of a video on your computer. Files dropped into the chat are not visible to local servers.

## Cursor and Windsurf

The command adds one entry to the app's MCP file and leaves the rest alone.

## Gemini CLI

`install gemini` runs `gemini mcp add`. The repository is also a Gemini CLI extension.

## VS Code

`install vscode` runs `code --add-mcp`. Use the tools from agent mode.

## Any other MCP client

```json
{
  "mcpServers": {
    "lipreading": { "command": "lipreading-mcp" }
  }
}
```

If the app cannot find the command, use the full path that `lipreading-mcp install` prints. Apps started from the desktop often do not see your shell's PATH.

For clients that only speak HTTP, run this and connect to `http://127.0.0.1:8765/mcp`:

```bash
lipreading-mcp serve --http --port 8765
```

It has no login, so keep it on your own machine.

## Update or remove

```bash
uv tool upgrade lipreading-mcp
```

```bash
uv tool uninstall lipreading-mcp
```

Downloads and finished analysis live in `~/.cache/lipreading-mcp`. Delete that folder to free the space.
