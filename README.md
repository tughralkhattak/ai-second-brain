# 🧠 AI Second Brain

Ask your own documents anything — and get answers by **meaning, not keywords** — running **100% offline** on your own machine. No cloud, no API keys, no data ever leaving your PC.

Drop your notes, PDFs, and Word docs in a folder, and the Second Brain turns them into a searchable memory you can talk to in plain English.

![AI Second Brain screenshot](screenshot.png)

> *"how much should I charge clients and why no discounts?"* → finds the right meeting note and answers **"$50/hour, no discounts below $40"** — even though the question never used the words "rate" or "50".

---

## ✨ Why this is different

Normal search matches **words**. This matches **meaning**. Ask *"where do I want to go on holiday?"* and it finds a note about a *"road trip to Hunza"* — no shared keywords at all. That's because it's a full **Retrieval-Augmented Generation (RAG)** pipeline:

1. **Read & chunk** every document (Markdown, text, code, PDF, Word).
2. **Embed** each chunk into a 768-dimension vector that captures its meaning, using a local embedding model (`nomic-embed-text`) via Ollama.
3. **Store** the vectors locally (normalized for fast cosine similarity).
4. **Ask:** your question is embedded too, the closest chunks are retrieved by cosine similarity, and a local LLM (`llama3.2`) writes an answer **grounded only in those chunks — with `[citations]`** to the source files.

Because every step runs on your hardware, it's ideal for **confidential documents** — legal, medical, financial, or just private — where sending data to ChatGPT isn't an option.

---

## 🛠️ Tech
| Part | How |
|---|---|
| Embeddings | Ollama + `nomic-embed-text` (768-dim) |
| Vector search | NumPy cosine similarity over normalized vectors |
| Answering | Ollama chat model (`llama3.2` by default), streamed |
| Backend | Python + Flask (streaming NDJSON) |
| Frontend | Single self-contained HTML/CSS/JS, no frameworks |
| Files | `.md .txt` + code, `.pdf` (pypdf), `.docx` (python-docx) |

No external services. No telemetry. Everything is local.

---

## 🚀 Setup

**Prerequisites:** [Python 3.10+](https://python.org) and [Ollama](https://ollama.com).

```bash
# 1. Get the models (one-time)
ollama pull nomic-embed-text     # embeddings
ollama pull llama3.2             # answering

# 2. Install Python deps
pip install -r requirements.txt

# 3. Run
python app.py
```

Open **http://127.0.0.1:5002**, point it at a folder of documents, click **Build index**, and start asking.
(On Windows you can just double-click `run.bat`.)

### Configuration (optional)
| Env var | Default | Purpose |
|---|---|---|
| `BRAIN_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `BRAIN_CHAT_MODEL` | `llama3.2` | answering model |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama endpoint |

---

## 📁 Structure
```
brain.py            RAG engine: file reading, chunking, embeddings, search, answering
app.py              Flask server (/, /status, /build, /ask streaming, /demo)
templates/index.html  The UI
sample_documents/   Example notes so you can try it immediately
run.bat             One-click launcher (Windows)
```

Put your own files in a `documents/` folder (git-ignored) — your data stays private.

## 📄 License
MIT
