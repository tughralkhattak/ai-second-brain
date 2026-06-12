"""
AI Second Brain — Flask web app.

Routes:
  GET  /         the UI
  GET  /status   JSON: ollama state, models, current index stats
  POST /build    {folder} -> (re)build the index from a folder of documents
  POST /ask      {query, k} -> streams NDJSON: a 'sources' line then 'token' lines
"""

import json
import re
from pathlib import Path

from flask import Flask, request, Response, render_template, jsonify
from markupsafe import Markup, escape

import brain

app = Flask(__name__)
HERE = Path(__file__).parent


def highlight_cites(text):
    """Escape text and wrap [citations] in a highlight span (for server render)."""
    safe = str(escape(text))
    safe = re.sub(r"\[([^\]]+)\]", r'<span class="cite">[\1]</span>', safe)
    return Markup(safe)


def default_docs():
    if (HERE / "documents").exists():
        return "documents"
    return "sample_documents"


@app.route("/")
def home():
    return render_template("index.html",
                           default_folder=default_docs(),
                           chat_model=brain.CHAT_MODEL,
                           embed_model=brain.EMBED_MODEL,
                           demo=None)


@app.route("/demo")
def demo():
    """Run a real query server-side and render the result (used for previews/tests)."""
    query = request.args.get("q", "what did we decide about pricing?")
    text, hits = brain.answer(query, k=4)
    return render_template("index.html",
                           default_folder=default_docs(),
                           chat_model=brain.CHAT_MODEL,
                           embed_model=brain.EMBED_MODEL,
                           demo={"query": query,
                                 "answer_html": highlight_cites(text),
                                 "sources": hits})


@app.route("/status")
def status():
    return jsonify({
        "ollama": brain.ollama_ready(),
        "models": brain.installed_models(),
        "embed_model": brain.EMBED_MODEL,
        "chat_model": brain.CHAT_MODEL,
        "index": brain.index_stats(),
    })


@app.route("/build", methods=["POST"])
def build():
    folder = (request.json or {}).get("folder") or default_docs()
    path = HERE / folder if not Path(folder).is_absolute() else Path(folder)
    if not path.exists():
        return jsonify({"error": f"Folder not found: {path}"}), 400
    try:
        stats = brain.build_index(path)
        return jsonify({"ok": True, **stats})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    body = request.json or {}
    query = (body.get("query") or "").strip()
    k = int(body.get("k", 5))
    if not query:
        return jsonify({"error": "Empty query"}), 400
    if not brain.index_exists():
        return jsonify({"error": "No index yet — build one first."}), 400

    def gen():
        try:
            for kind, payload in brain.answer_stream(query, k=k):
                if kind == "sources":
                    yield json.dumps({"type": "sources", "sources": payload}) + "\n"
                else:
                    yield json.dumps({"type": "token", "text": payload}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(gen(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    print("AI Second Brain → http://127.0.0.1:5002")
    app.run(host="127.0.0.1", port=5002, threaded=True)
