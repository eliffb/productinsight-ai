# Live demo deployment

https://shop.elifbarlik.dev. Streamlit UI only; the REST API has no authentication and is not deployed.

- `compose.yml`: one container, read-only filesystem, memory/CPU/pid limits, no host ports (reached through the shared Caddy).
- `shop.caddy`: vhost with TLS and a 1 MB body cap.
- Without `GEMINI_API_KEY` the app runs in **offline mode** (BM25 + rule-based filters). With a dedicated demo key it uses
  hybrid retrieval + Gemini answers, metered per IP and per UTC day by `src/demo_guard.py`; when the budget is spent it
  falls back to offline mode instead of failing.
- Enable Gemini: put the key in `/opt/portfolio/shop/.env`, run `docker compose run --rm shop-ui python build_index.py`
  once (builds the 51-product index into the `embeddings` volume), then `docker compose up -d --force-recreate`.
