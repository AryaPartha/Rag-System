"""
MCP (Model Context Protocol) server exposing the RAG document index as a tool.

Run (stdio transport, e.g. for an MCP client or `mcp dev`):

    MCP_API_KEY=your-secret python -m mcp_server.server

The tool takes an api_key argument that is checked against MCP_API_KEY. This is a
simple shared-secret check suited to local/internal use; for a networked
deployment, move auth to the transport (e.g. an Authorization header).
"""

import os

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

from mcp.server.mcpserver import MCPServer  # noqa: E402

from mcp_server import tools  # noqa: E402

mcp = MCPServer("rag-documents")


@mcp.tool()
def search_documents(query: str, top_k: int = 3, api_key: str = "") -> dict:
    """Search the uploaded documents and return the most relevant text chunks.

    Args:
        query: Natural-language question or keywords (max 1000 characters).
        top_k: Number of chunks to return, 1 to 10 (default 3).
        api_key: Shared secret; must match the server's MCP_API_KEY.

    Returns:
        {"ok": true, "count": n, "results": [{"title", "text", "score", "doc_id"}]}
        or {"ok": false, "error": {"code", "message", "retryable"}}.
    """
    return tools.search_documents(query, top_k=top_k, api_key=api_key)


if __name__ == "__main__":
    mcp.run()
