FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ATLAS_HOST=0.0.0.0 ATLAS_DATA=/app/data
WORKDIR /app
RUN useradd --create-home atlas && mkdir /app/data && chown atlas:atlas /app/data
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=atlas:atlas app.py engine.py storage.py context_engine.py hazards.py resnet_engine.py ./
COPY models/ ./models/
COPY static/ ./static/
COPY templates/ ./templates/
COPY examples/ ./examples/
USER atlas
EXPOSE 8742
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8742/api/health',timeout=3)"
CMD ["python","app.py"]


