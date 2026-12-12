import pytest
from fastapi.testclient import TestClient

import web
from src.demo_guard import DemoGuard
from src.rag_core import ProductRAG


@pytest.fixture
def client(bm25_retriever, tmp_path):
    rag = ProductRAG(bm25_retriever, llm=None)
    guard = DemoGuard(str(tmp_path / "state.json"), per_ip_daily=1, global_daily=5)
    with TestClient(web.create_app(rag=rag, offline=rag, guard=guard)) as c:
        yield c


def test_catalogue_and_page(client):
    assert len(client.get("/api/products").json()["products"]) == 6
    page = client.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]


def test_chat_returns_product_ids(client):
    data = client.post("/api/chat", json={"query": "black kurta under 2000"}).json()
    assert data["ids"] == [1] and data["ai"] is False


def test_unknown_product_and_missing_photo_search(client):
    assert client.get("/img/999").status_code == 404
    assert client.get("/api/products/1/similar").json() == {"ids": []}
    assert client.post("/api/photo", content=b"not an image").status_code == 503
