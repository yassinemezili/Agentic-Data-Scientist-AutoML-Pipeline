FROM node:20-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data FRONTEND_DIR=/srv/frontend/dist
WORKDIR /srv
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 8 -r requirements.txt
COPY backend/app ./app
COPY --from=web /web/dist ./frontend/dist
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
