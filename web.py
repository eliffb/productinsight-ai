"""Storefront with the shopping assistant beside it:  uvicorn web:app

    GET  /                          the shop (static page)
    GET  /api/products              catalogue
    GET  /api/products/{id}/similar nearest neighbours from the stored vectors (no API call)
    POST /api/chat                  grounded assistant answer
    POST /api/photo                 raw JPEG/PNG body -> visually similar products

With DEMO_MODE=1 the two paid calls (chat, photo) are metered per visitor and per day (src/demo_guard.py);
when the budget is gone, chat falls back to keyword search and photo search says so.
"""
import io
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.config import currency_symbol
from src.demo_guard import DemoGuard
from src.factory import build_offline_rag, build_rag
from src.logging_utils import get_logger
from src.rag_core import ProductRAG

log = get_logger("web")

STATIC = Path(__file__).parent / "static"
DEMO_MODE = os.getenv("DEMO_MODE") == "1"
MAX_QUERY_CHARS = int(os.getenv("DEMO_MAX_QUERY_CHARS", "200"))
MAX_PHOTO_BYTES = 2 * 1024 * 1024
# Below this cosine similarity a photo is treated as "nothing like it in the shop".
PHOTO_MIN_SIMILARITY = float(os.getenv("PHOTO_MIN_SIMILARITY", "0.7"))
# ...and matches much weaker than the best one are noise, not alternatives.
PHOTO_MAX_GAP = 0.15
Image.MAX_IMAGE_PIXELS = 25_000_000

CSP = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    history: List[Turn] = Field(default_factory=list, max_length=20)


def client_ip(request: Request) -> Optional[str]:
    """Caddy sets X-Forwarded-For; nothing else can reach the container."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else None)


def product_json(p) -> dict:
    return {
        "id": p.product_id, "name": p.name, "description": p.description, "price": p.price,
        "color": p.color, "category": p.category,
        "image": f"/img/{p.product_id}" if p.image_path and p.image_path.exists() else None,
        "sizeChart": bool(p.size_chart_path and p.size_chart_path.exists()),
    }


def create_app(rag: Optional[ProductRAG] = None, offline: Optional[ProductRAG] = None,
               guard: Optional[DemoGuard] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = rag or build_rag()
        app.state.offline = offline or build_offline_rag()
        app.state.guard = guard or DemoGuard(
            os.getenv("DEMO_STATE_PATH", ".cache/demo_state.json"),
            per_ip_daily=int(os.getenv("DEMO_LLM_PER_IP_DAILY", "15")),
            global_daily=int(os.getenv("DEMO_LLM_GLOBAL_DAILY", "300")),
        )
        # photo search runs on our own CPU, not on the paid API: its own, roomier limit
        app.state.photo_guard = DemoGuard(
            os.getenv("DEMO_PHOTO_STATE_PATH", ".cache/demo_photo.json"), per_ip_daily=40, global_daily=600)
        if app.state.rag.retriever.image_search_available:
            try:  # load the model now instead of on the first visitor's request
                app.state.rag.retriever.clip_embedder.embed_text("warm up")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not preload the image model: %s", type(exc).__name__)
        products = app.state.rag.retriever.products
        app.state.products = {p.product_id: p for p in products}
        app.state.rows = {p.product_id: i for i, p in enumerate(products)}
        yield

    app = FastAPI(title="ProductInsight Shop", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def allowed(request: Request) -> bool:
        return not DEMO_MODE or request.app.state.guard.allow(client_ip(request))

    def get_product(request: Request, pid: int):
        product = request.app.state.products.get(pid)
        if product is None:
            raise HTTPException(404, "unknown product")
        return product

    @app.get("/health")
    def health(request: Request):
        r = request.app.state.rag
        return {"status": "ok", "products": len(r.retriever.products), "dense": r.retriever.dense_available,
                "photo_search": r.retriever.image_search_available, "llm": r.llm is not None}

    @app.get("/api/products")
    def products(request: Request):
        return {"currency": currency_symbol, "maxQuery": MAX_QUERY_CHARS,
                "photoSearch": request.app.state.rag.retriever.image_search_available,
                "products": [product_json(p) for p in request.app.state.products.values()]}

    @app.get("/img/{pid}")
    def image(pid: int, request: Request):
        product = get_product(request, pid)  # only paths listed in the catalogue are ever served
        if not (product.image_path and product.image_path.exists()):
            raise HTTPException(404, "no image")
        return FileResponse(product.image_path, headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/products/{pid}/size-chart")
    def size_chart(pid: int, request: Request):
        product = get_product(request, pid)
        if not (product.size_chart_path and product.size_chart_path.exists()):
            raise HTTPException(404, "no size chart")
        frame = pd.read_csv(product.size_chart_path).fillna("")
        return {"columns": list(frame.columns), "rows": frame.astype(str).values.tolist()}

    @app.get("/api/products/{pid}/similar")
    def similar(pid: int, request: Request):
        get_product(request, pid)
        retriever = request.app.state.rag.retriever
        store = retriever.store
        if store is None:
            return {"ids": []}
        row = request.app.state.rows[pid]
        scores = {}
        for index in (store.text_index, store.image_index):
            vector = index.reconstruct(row)
            for i, score in store._search(index, vector, k=index.ntotal):
                scores[i] = scores.get(i, 0.0) + score
        mine = retriever.products[row].category  # same kind of garment first
        best = sorted((i for i in scores if i != row),
                      key=lambda i: (retriever.products[i].category != mine, -scores[i]))[:4]
        return {"ids": [retriever.products[i].product_id for i in best]}

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        if DEMO_MODE and len(body.query) > MAX_QUERY_CHARS:
            raise HTTPException(422, "query too long")
        state = request.app.state
        active = state.rag
        limited = active.llm is not None and not allowed(request)
        if limited:
            active = state.offline
        history = [{"role": t.role, "content": t.content[:600]} for t in body.history[-6:]]
        resp = active.answer(body.query, history=history, k=6, use_image=True)
        return {"message": resp.message, "ids": [p.product_id for p in resp.products], "limited": limited,
                "filters": resp.search.parsed.describe() if resp.search.parsed.has_filters else "",
                "ai": resp.llm_used,
                "mode": resp.search.mode}

    @app.post("/api/photo")
    async def photo(request: Request):
        retriever = request.app.state.rag.retriever
        if not retriever.image_search_available:
            raise HTTPException(503, "photo search is not available")
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "image too large")
        try:
            picture = Image.open(io.BytesIO(bytes(data)))
            if picture.format not in ("JPEG", "PNG"):
                raise ValueError("unsupported format")
            picture = picture.convert("RGB")
            picture.thumbnail((768, 768))
        except Exception as exc:  # noqa: BLE001 - corrupt / unsupported / oversized image
            raise HTTPException(415, "could not read that image") from exc
        if DEMO_MODE and not request.app.state.photo_guard.allow(client_ip(request)):
            raise HTTPException(429, "daily limit reached")

        def search():
            # re-encoded copy: no EXIF, nothing from the uploader's file name; removed right after
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "query.jpg")
                picture.save(path, "JPEG", quality=85)
                return retriever.search_by_image(path, k=6)

        try:
            hits = await run_in_threadpool(search)
        except Exception as exc:  # noqa: BLE001
            log.warning("photo search failed: %s", type(exc).__name__)
            raise HTTPException(502, "photo search failed") from exc
        floor = max(PHOTO_MIN_SIMILARITY, hits[0].score - PHOTO_MAX_GAP) if hits else 0.0
        return {"ids": [h.product.product_id for h in hits if h.score >= floor],
                "scores": [round(h.score, 3) for h in hits]}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
