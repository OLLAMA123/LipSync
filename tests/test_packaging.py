"""Things that break a release or a directory listing without breaking any code."""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def load(name):
    return json.loads((ROOT / name).read_text("utf-8"))


def test_every_manifest_has_the_same_version():
    from lipreading_mcp import __version__

    server = load("server.json")
    versions = {
        tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"],
        server["version"],
        server["packages"][0]["version"],
        load(".claude-plugin/plugin.json")["version"],
        load("gemini-extension.json")["version"],
        __version__,
    }
    assert len(versions) == 1, versions


def test_the_mcp_registry_can_verify_the_package():
    server = load("server.json")
    assert f"<!-- mcp-name: {server['name']} -->" in (ROOT / "README.md").read_text("utf-8")
    assert len(server["description"]) <= 100


def test_links_between_documents_resolve():
    for page in [*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), ROOT / "llms.txt"]:
        text = re.sub(r"```.*?```", "", page.read_text("utf-8"), flags=re.S)
        for link in re.findall(r'(?:src|href)="([^"]+)"|\]\(([^)\s]+)\)', text):
            target = (link[0] or link[1]).split("#")[0]
            if target and not target.startswith(("http", "mailto:")):
                assert (page.parent / target).exists(), f"{page.name} links to {target}"
