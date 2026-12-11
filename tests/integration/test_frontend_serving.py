"""Integration tests verifying the simple Web Frontend is served cleanly by FastAPI."""

from __future__ import annotations

from httpx import AsyncClient


async def test_frontend_index_and_static_assets_served(api_client: AsyncClient) -> None:
    index_res = await api_client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "Universal RAG Platform" in index_res.text
    assert "/static/js/app.js" in index_res.text

    css_res = await api_client.get("/static/styles.css")
    assert css_res.status_code == 200
    assert "--accent" in css_res.text

    api_js = await api_client.get("/static/js/api.js")
    assert api_js.status_code == 200
    assert "/api/v1/rag/query" in api_js.text

    app_js = await api_client.get("/static/js/app.js")
    assert app_js.status_code == 200
    assert "escapeHtml" in app_js.text
