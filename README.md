# chat-yt

Deployment-ready YouTube transcript RAG API with FastAPI.

## API Endpoints

- `GET /` : health and status
- `POST /build` : build transcript index
- `GET /chat?query=...` : ask questions from indexed transcript

## Local Run

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Deploy On Railway

This repo already includes:
- `Procfile`
- `railway.json`

### One-click deploy steps

1. Go to Railway dashboard.
2. Create `New Project` -> `Deploy from GitHub repo`.
3. Select this repo: `zahid-013/chat-yt`.
4. Railway will build automatically from `requirements.txt`.
5. Start command is auto-set by `railway.json`.

### Environment Variables (optional)

If you want generated answers from Hugging Face LLM instead of context-only output, set one of:
- `HUGGINGFACEHUB_API_TOKEN`
- `HF_TOKEN`

Optional model override:
- `HF_REPO_ID` (default: `meta-llama/Llama-3.3-70B-Instruct`)

## First API Use After Deploy

1. Build index:

```bash
curl -X POST "https://<your-railway-domain>/build" \
  -H "Content-Type: application/json" \
  -d '{"video_url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'
```

2. Ask question:

```bash
curl "https://<your-railway-domain>/chat?query=What%20is%20the%20video%20about?"
```
