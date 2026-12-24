"""LipSync: an MCP server that lets AI models read lips in video."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lipreading-mcp")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0"
