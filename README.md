# Chaoxing DS Proxy

`Chaoxing DS Proxy` is a small FastAPI backend for answer-assistance workflows built around DeepSeek.

It provides two API endpoints:

- `POST /api/ask`
  Forwards a question to the DeepSeek Chat Completions API and returns a short-form answer.
- `POST /api/decrypt`
  Decodes custom Chaoxing-style webfont obfuscation using glyph-name mapping and pixel matching.

The service was originally deployed on a VPS as a lightweight personal backend.

## Features

- FastAPI-based HTTP API
- DeepSeek chat completion relay
- Optional concise analysis mode
- Custom font decryption for obfuscated question text
- CORS enabled for browser-based clients
- File and stdout logging

## API

### `POST /api/ask`

Request body:

```json
{
  "api_key": "sk-...",
  "question": "题目内容",
  "model": "deepseek-chat",
  "analysis": false
}
```

Response:

```json
{
  "answer": "B",
  "tokens": 123
}
```

### `POST /api/decrypt`

Request body:

```json
{
  "text": ["乱码题目文本"],
  "b64": "base64-font-data"
}
```

Response:

```json
{
  "text": ["解密后的文本"]
}
```

### `GET /`

Health check:

```json
{
  "status": "ok",
  "version": "3.0"
}
```

## Requirements

- Python 3.9+
- A DeepSeek API key supplied per request
- System fonts for the font-matching fallback path

Python packages:

- `fastapi`
- `uvicorn`
- `httpx`
- `fonttools`
- `pillow`
- `numpy`
- `pydantic`

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the server:

```bash
uvicorn main:app --host 0.0.0.0 --port 8089
```

## Notes

- This project is designed for personal/self-hosted use.
- The current implementation expects the caller to provide a DeepSeek API key.
- Logging is configured to write to `/var/log/ds-proxy.log` in the original VPS deployment. You may want to change that path for local development.
