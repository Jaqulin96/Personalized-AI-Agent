"""Flask Web Server & REST API for the Personalized Resume AI Agent."""
import os
import re

from flask import Flask, jsonify, request, send_from_directory

import config
from agent import PersonalizedResumeAgent

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload cap

agent = PersonalizedResumeAgent()

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
ALLOWED_EXTENSIONS = {".md", ".txt", ".json", ".pdf"}


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "status": agent.public_status()})


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify(agent.public_status())


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Please enter a question or message."}), 400
    result = agent.ask(prompt)
    return jsonify(result)


@app.route("/api/config", methods=["POST"])
def update_config():
    data = request.get_json(silent=True) or {}
    updated = agent.update_config(data)
    return jsonify({"ok": True, "status": updated})


@app.route("/api/documents", methods=["GET"])
def list_documents():
    return jsonify(
        {
            "documents": agent.store.list_documents(),
            "chunks": agent.store.list_chunks(),
            "database": agent.store.stats(),
        }
    )


@app.route("/api/documents/reindex", methods=["POST"])
def reindex_documents():
    stats = agent.reindex_documents()
    return jsonify({"ok": True, "database": stats, "documents": agent.store.list_documents()})


@app.route("/api/documents/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file part in upload request."}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "No file selected."}), 400

    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Allowed: .md, .txt, .json, .pdf"}), 400

    safe_name = SAFE_FILENAME_RE.sub("_", os.path.basename(f.filename))
    dest = os.path.join(config.DOCUMENTS_DIR, safe_name)
    f.save(dest)

    # Validate readability immediately
    try:
        from ingest import read_document_text
        read_document_text(dest)
    except Exception as exc:
        if os.path.exists(dest):
            os.remove(dest)
        return jsonify({"error": str(exc)}), 400

    stats = agent.reindex_documents()
    return jsonify(
        {
            "ok": True,
            "filename": safe_name,
            "database": stats,
            "documents": agent.store.list_documents(),
        }
    )


@app.route("/api/documents/<filename>", methods=["DELETE"])
def delete_document(filename):
    safe_name = os.path.basename(filename)
    if safe_name == "M_Jaqulin_Simran_Resume.md":
        return jsonify({"error": "The primary attached resume cannot be deleted from the UI."}), 400
    path = os.path.join(config.DOCUMENTS_DIR, safe_name)
    if not os.path.isfile(path):
        return jsonify({"error": "Document not found."}), 404
    os.remove(path)
    stats = agent.reindex_documents()
    return jsonify({"ok": True, "database": stats, "documents": agent.store.list_documents()})


@app.route("/api/calendar/availability", methods=["GET"])
def calendar_availability():
    target_date = request.args.get("date")
    return jsonify(agent.calendar.get_available_slots(target_date=target_date))


@app.route("/api/calendar/bookings", methods=["GET"])
def calendar_bookings():
    return jsonify({"provider": agent.calendar.mode_label, "bookings": agent.calendar.list_bookings()})


@app.route("/api/calendar/book", methods=["POST"])
def calendar_book():
    data = request.get_json(silent=True) or {}
    date_str = (data.get("date") or "").strip()
    time_slot = (data.get("time_slot") or "").strip()
    if not date_str or not time_slot:
        return jsonify({"ok": False, "error": "Both date and time_slot are required."}), 400
    res = agent.calendar.book_slot(
        date_str=date_str,
        time_slot=time_slot,
        title=(data.get("title") or "Interview with M Jaqulin Simran").strip(),
        attendee_name=(data.get("attendee_name") or "Hiring Manager").strip(),
        attendee_email=(data.get("attendee_email") or "").strip(),
        duration_minutes=int(data.get("duration_minutes") or 30),
        notes=(data.get("notes") or "").strip(),
    )
    status_code = 200 if res.get("ok") else 409
    return jsonify(res), status_code


@app.route("/api/calendar/bookings/<booking_id>", methods=["DELETE"])
def calendar_cancel(booking_id):
    res = agent.calendar.cancel_booking(booking_id)
    status_code = 200 if res.get("ok") else 404
    return jsonify(res), status_code


if __name__ == "__main__":
    cfg = config.get_default_config()
    host = cfg["host"]
    port = cfg["port"]
    print("=" * 64)
    print("Personalized Resume AI Agent — M Jaqulin Simran")
    print("Local DB : %s (%d chunks)" % (agent.store.backend_name, len(agent.store.list_chunks())))
    print("LLM Mode : %s" % agent.cfg["llm_provider"])
    print("Calendar : %s" % agent.calendar.mode_label)
    print("Open UI  : http://%s:%d" % (host, port))
    print("=" * 64)
    app.run(host=host, port=port, debug=False)
