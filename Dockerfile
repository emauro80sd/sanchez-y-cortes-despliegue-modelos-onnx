# Imagen del servicio de predicción: FastAPI + ONNX Runtime + el modelo del bucket.
#
# El modelo NO está en el repositorio. Antes de construir, la etapa build lo descarga
# del bucket a artefactos/ (python -m scripts.descargar_artefactos --solo-modelo).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY artefactos/model.onnx artefactos/metadata.json modelo/

ARG MODEL_VERSION=desconocida
ARG GIT_SHA=local
LABEL org.opencontainers.image.title="mnist-onnx" \
      org.opencontainers.image.description="Reconocimiento de dígitos con un modelo ONNX (proyecto final MLOps)" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      modelo.version="${MODEL_VERSION}"

ENV MODEL_PATH=/app/modelo/model.onnx \
    MODEL_METADATA_PATH=/app/modelo/metadata.json \
    GIT_SHA=${GIT_SHA} \
    ENTORNO=local \
    PORT=8080

# Usuario sin privilegios
RUN useradd --create-home --uid 10001 servicio && chown -R servicio /app
USER servicio

EXPOSE 8080
# El puerto se puede cambiar con la variable PORT
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips '*'"]
