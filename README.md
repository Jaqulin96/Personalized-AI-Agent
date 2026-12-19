# Personalized Resume AI Agent — M Jaqulin Simran

An end-to-end **Personalized AI Agent (RAG + Calendar Tool)** built directly from your workflow diagram and strictly grounded on the attached 4-page resume for **M Jaqulin Simran**.

## Architecture Mapping

| Diagram Box | Implementation |
| --- | --- |
| **Prompt** | Web Chat UI ([index.html](static/index.html)), REST API (`POST /api/chat`), and CLI ([cli.py](cli.py)) |
| **Personal Documents** | `data/documents/M_Jaqulin_Simran_Resume.md` (verbatim 4-page transcription with exact page markers & sections) + UI upload for `.md`, `.txt`, `.json`, `.pdf` |
| **Local Database (RAG)** | Pluggable store in [rag_store.py](rag_store.py): **SQLite Hybrid (BM25 + Word/Char TF-IDF)** out of the box (zero extra installs), plus ready-to-use **DuckDB** and **ChromaDB** backends |
| **LLM Backend** | Pluggable router in [llm_backends.py](llm_backends.py): **Gemini API**, **OpenAI API**, **Anthropic Claude API**, **Custom/Ollama OpenAI-compatible**, and a **Built-in Grounded RAG Engine** (works immediately with no API key!) |
| **Calendar Tool** | Bidirectional [calendar_tool.py](calendar_tool.py): **Calendly API v2** when `CALENDLY_API_KEY` is set, plus a built-in **Local SQLite Calendar** for instant availability checking, booking, and cancellation |
| **Response** | Strictly resume-grounded answers with inline `[Page · Section]` citations and honest refusals for unmentioned facts |

## Quick Start (Windows)

Double-click **`start.bat`** or run from PowerShell:

```powershell
$env:PATH = "C:\ProgramData\Anaconda3;C:\ProgramData\Anaconda3\Library\bin;C:\ProgramData\Anaconda3\Scripts;" + $env:PATH
cd C:\Users\PF\.gemini\antigravity\scratch\personalized-resume-agent
python app.py
```

Then open **http://127.0.0.1:5050** in your browser.

### Optional CLI Mode

```powershell
python cli.py "What is her current role and responsibilities?"
```

## Connecting Gemini / OpenAI / Claude / Calendly

Either configure them directly inside the **Settings** tab in the web UI (session-only, never written to source files), or copy `.env.example` to `.env`:

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash

CALENDLY_API_KEY=your_calendly_personal_access_token
CALENDLY_EVENT_URL=https://calendly.com/your-link
```

## Using DuckDB or ChromaDB

On Python 3.9+, install the optional packages and set `DB_BACKEND=duckdb` or `DB_BACKEND=chroma` in `.env`:

```bash
pip install duckdb chromadb pypdf
```

## Strict Resume Grounding

The agent is configured to **only answer from the attached resume**. If you ask about details not present in the PDF (such as expected salary/CTC, notice period, Python/AWS/Java skills, or unrelated trivia), it will explicitly decline instead of hallucinating.
