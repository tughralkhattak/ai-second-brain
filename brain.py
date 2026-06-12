"""
AI Second Brain — core engine.

Turns a folder of your documents into a searchable "memory" you can ask
questions in plain English. It works by *meaning*, not keywords:

  1. Read & chunk every document.
  2. Turn each chunk into an embedding (a vector capturing its meaning) via Ollama.
  3. Store the vectors locally.
  4. To answer a question: embed the question, find the closest chunks by
     cosine similarity, and have a local LLM write an answer grounded in them.

Everything runs offline on your own machine. No cloud, no API keys.
"""

import os
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

OLLAMA_URL  = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("BRAIN_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL  = os.environ.get("BRAIN_CHAT_MODEL", "llama3.2")

HERE       = Path(__file__).parent
INDEX_VEC  = HERE / "index_vectors.npy"
INDEX_META = HERE / "index_meta.json"

TEXT_EXT = {".txt", ".md", ".markdown", ".py", ".js", ".ts", ".html", ".css",
            ".json", ".csv", ".log", ".rst", ".java", ".c", ".cpp", ".cs",
            ".go", ".rb", ".php", ".sh", ".yml", ".yaml", ".sql", ".xml"}


# ----------------------------- Ollama HTTP -----------------------------

def _post(path, payload, stream=False, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL + path, data=data,
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=timeout)
    if stream:
        return resp  # caller iterates lines
    return json.loads(resp.read().decode("utf-8"))


def embed(text):
    """Return the embedding vector for a piece of text."""
    out = _post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text})
    return np.asarray(out["embedding"], dtype=np.float32)


def ollama_ready():
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=4)
        return True
    except Exception:
        return False


def installed_models():
    try:
        out = json.loads(urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=4)
                         .read().decode("utf-8"))
        return [m["name"] for m in out.get("models", [])]
    except Exception:
        return []


# ----------------------------- File reading -----------------------------

def read_file(path):
    """Extract text from a supported file. Returns '' if unreadable."""
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            return "\n".join((pg.extract_text() or "") for pg in reader.pages)
        if ext == ".docx":
            import docx
            return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
        if ext in TEXT_EXT:
            return p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"  ! could not read {p.name}: {e}")
    return ""


def chunk_text(text, size=900, overlap=150):
    """Split text into overlapping chunks on paragraph/sentence boundaries."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, buf = [], ""
    for para in paras:
        if len(buf) + len(para) + 2 <= size:
            buf = (buf + "\n\n" + para).strip()
        else:
            if buf:
                chunks.append(buf)
            if len(para) <= size:
                buf = para
            else:
                # hard-split an oversized paragraph
                for i in range(0, len(para), size - overlap):
                    chunks.append(para[i:i + size])
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks


# ----------------------------- Index build -----------------------------

def iter_files(docs_dir):
    for root, _dirs, files in os.walk(docs_dir):
        if any(part.startswith(".") for part in Path(root).parts):
            continue
        for fn in files:
            ext = Path(fn).suffix.lower()
            if ext in TEXT_EXT or ext in {".pdf", ".docx"}:
                yield Path(root) / fn


def build_index(docs_dir, progress=None):
    """Read every doc, embed its chunks, save the index. Returns stats dict."""
    docs_dir = Path(docs_dir)
    vectors, meta = [], []
    files = list(iter_files(docs_dir))
    if not files:
        raise RuntimeError(f"No supported documents found in {docs_dir}")

    for fi, fpath in enumerate(files, 1):
        if progress:
            progress(f"Reading ({fi}/{len(files)}): {fpath.name}")
        text = read_file(fpath)
        chunks = chunk_text(text)
        for ci, chunk in enumerate(chunks):
            try:
                vec = embed(chunk)
            except Exception as e:
                print(f"  ! embed failed for {fpath.name}#{ci}: {e}")
                continue
            vectors.append(vec)
            meta.append({
                "file": str(fpath.relative_to(docs_dir)),
                "path": str(fpath),
                "chunk": ci,
                "text": chunk,
            })

    if not vectors:
        raise RuntimeError("Nothing could be embedded (all files empty/unreadable).")

    arr = np.vstack(vectors).astype(np.float32)
    # pre-normalize for fast cosine similarity
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    np.save(INDEX_VEC, arr)
    INDEX_META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    return {"files": len(files), "chunks": len(meta), "dims": int(arr.shape[1])}


def index_exists():
    return INDEX_VEC.exists() and INDEX_META.exists()


def load_index():
    arr = np.load(INDEX_VEC)
    meta = json.loads(INDEX_META.read_text(encoding="utf-8"))
    return arr, meta


def index_stats():
    if not index_exists():
        return None
    arr, meta = load_index()
    files = sorted({m["file"] for m in meta})
    return {"files": len(files), "chunks": len(meta), "file_list": files}


# ----------------------------- Search + RAG -----------------------------

def search(query, k=5):
    """Return the k most semantically similar chunks to the query."""
    arr, meta = load_index()
    q = embed(query)
    q = q / (np.linalg.norm(q) or 1.0)
    sims = arr @ q                       # cosine sim (arr already normalized)
    idx = np.argsort(-sims)[:k]
    results = []
    for i in idx:
        m = dict(meta[int(i)])
        m["score"] = float(sims[int(i)])
        results.append(m)
    return results


SYSTEM = (
    "You are a precise research assistant answering questions using ONLY the "
    "provided excerpts from the user's own documents. Cite the source file in "
    "[brackets] after facts you use. If the excerpts do not contain the answer, "
    "say so plainly instead of guessing."
)


def build_prompt(query, hits):
    context = "\n\n".join(
        f"[{h['file']}]\n{h['text']}" for h in hits
    )
    return (
        f"Here are excerpts from my documents:\n\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer using only the excerpts above, citing files in [brackets]."
    )


def answer_stream(query, k=5):
    """Yield ('sources', hits) once, then ('token', str) chunks of the answer."""
    hits = search(query, k=k)
    yield ("sources", hits)
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(query, hits)},
        ],
        "stream": True,
        "options": {"temperature": 0.2},
    }
    resp = _post("/api/chat", payload, stream=True)
    for raw in resp:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        tok = obj.get("message", {}).get("content", "")
        if tok:
            yield ("token", tok)
        if obj.get("done"):
            break


def answer(query, k=5):
    """Non-streaming convenience: returns (text, hits)."""
    hits, parts = None, []
    for kind, payload in answer_stream(query, k=k):
        if kind == "sources":
            hits = payload
        else:
            parts.append(payload)
    return "".join(parts), hits
