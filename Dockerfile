FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional: local CLIP for photo search (CPU build of torch, model baked into the image).
ARG WITH_CLIP=0
ENV HF_HOME=/app/.hf
RUN if [ "$WITH_CLIP" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir transformers && \
      python -c "from transformers import CLIPModel, CLIPProcessor as P; m='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(m); P.from_pretrained(m)" ; \
    fi

COPY src ./src
COPY static ./static
COPY api.py app.py web.py build_index.py ./

RUN mkdir -p embeddings .cache && useradd --create-home app && chown -R app embeddings .cache
USER app

EXPOSE 8000 8501
# Default: REST API. Override for the UI:  streamlit run app.py --server.port 8501 --server.address 0.0.0.0
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
