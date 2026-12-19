"""
Core Personalized AI Agent Orchestrator.
Implements the exact architecture diagram:
    1. Prompt -> LLM backend
    2. LLM backend --(query)--> Local database (DuckDB / ChromaDB / SQLite) --(context)--> LLM backend
    3. LLM backend <-> Calendly API / Local Calendar tool (when scheduling intent detected)
    4. LLM backend -> Grounded Response (strictly from attached resume!)
"""
import time
from typing import Dict

import config
from calendar_tool import CalendarTool
from ingest import load_all_documents
from llm_backends import generate_response
from rag_store import create_rag_store


class PersonalizedResumeAgent:
    def __init__(self, overrides: Dict = None):
        self.cfg = config.get_default_config()
        if overrides:
            self.cfg.update(overrides)

        self.store = create_rag_store(
            backend=self.cfg.get("db_backend", "auto"),
            sqlite_path=config.SQLITE_DB_PATH,
            duckdb_path=config.DUCKDB_PATH,
            chroma_dir=config.CHROMA_DIR,
        )
        self.calendar = CalendarTool(
            sqlite_path=config.SQLITE_DB_PATH,
            api_key=self.cfg.get("calendly_api_key", ""),
            event_url=self.cfg.get("calendly_event_url", ""),
        )
        self.reindex_documents()

    def reindex_documents(self) -> Dict:
        """Ingest all personal documents (resume, LinkedIn profile, notes) into the local DB."""
        chunks = load_all_documents(config.DOCUMENTS_DIR)
        self.store.replace_all(chunks)
        return self.store.stats()

    def update_config(self, updates: Dict) -> Dict:
        allowed = {
            "llm_provider", "gemini_api_key", "gemini_model",
            "openai_api_key", "openai_model", "openai_base_url",
            "anthropic_api_key", "anthropic_model",
            "custom_base_url", "custom_model", "custom_api_key",
            "top_k", "calendly_api_key", "calendly_event_url",
        }
        for k, v in updates.items():
            if k in allowed:
                # Preserve existing secret if user leaves field blank unless explicitly clearing
                if k.endswith("_api_key") and v == "__UNCHANGED__":
                    continue
                self.cfg[k] = v

        self.calendar.update_credentials(
            api_key=self.cfg.get("calendly_api_key", ""),
            event_url=self.cfg.get("calendly_event_url", ""),
        )
        return self.public_status()

    def public_status(self) -> Dict:
        """Return safe status metadata (never exposes raw API keys)."""
        return {
            "llm_provider": self.cfg.get("llm_provider", "local_grounded"),
            "gemini_model": self.cfg.get("gemini_model"),
            "openai_model": self.cfg.get("openai_model"),
            "openai_base_url": self.cfg.get("openai_base_url"),
            "anthropic_model": self.cfg.get("anthropic_model"),
            "custom_base_url": self.cfg.get("custom_base_url"),
            "custom_model": self.cfg.get("custom_model"),
            "has_gemini_key": bool(self.cfg.get("gemini_api_key")),
            "has_openai_key": bool(self.cfg.get("openai_api_key")),
            "has_anthropic_key": bool(self.cfg.get("anthropic_api_key")),
            "has_calendly_key": bool(self.cfg.get("calendly_api_key")),
            "calendly_event_url": self.cfg.get("calendly_event_url", ""),
            "calendar_mode": self.calendar.mode,
            "calendar_label": self.calendar.mode_label,
            "top_k": int(self.cfg.get("top_k", 6)),
            "database": self.store.stats(),
            "documents": self.store.list_documents(),
        }

    def ask(self, prompt: str) -> Dict:
        """Run one full agent turn and return answer + citations + live workflow trace."""
        t0 = time.time()
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"error": "Prompt cannot be empty."}

        trace = []
        trace.append(
            {
                "node": "prompt",
                "label": "Prompt Received",
                "detail": clean_prompt[:120],
                "duration_ms": 1,
                "active": True,
            }
        )

        # Step 1: Detect if Calendar Tool is needed
        t_cal = time.time()
        cal_intent = self.calendar.detect_calendar_intent(clean_prompt)
        calendar_output = None
        if cal_intent:
            calendar_output = self.calendar.execute_for_prompt(clean_prompt, cal_intent)
            trace.append(
                {
                    "node": "calendar",
                    "label": "Calendar Tool (%s)" % self.calendar.mode_label,
                    "detail": "Action: %s" % calendar_output.get("action"),
                    "duration_ms": int((time.time() - t_cal) * 1000),
                    "active": True,
                }
            )
        else:
            trace.append(
                {
                    "node": "calendar",
                    "label": "Calendar Tool",
                    "detail": "Not needed for this query",
                    "duration_ms": 0,
                    "active": False,
                }
            )

        # Step 2: Query Local RAG Database (always query for resume grounding!)
        t_rag = time.time()
        top_k = int(self.cfg.get("top_k", 6))
        retrieved = self.store.query(clean_prompt, top_k=top_k) if not cal_intent else []
        rag_ms = int((time.time() - t_rag) * 1000)
        trace.append(
            {
                "node": "rag_db",
                "label": "Local DB (%s)" % self.store.backend_name,
                "detail": "Retrieved %d chunks" % len(retrieved) if retrieved else "Skipped (calendar action)",
                "duration_ms": rag_ms,
                "active": bool(retrieved),
            }
        )

        # Step 3: LLM Backend generates grounded answer
        t_llm = time.time()
        error_note = None
        try:
            llm_res = generate_response(
                prompt=clean_prompt,
                retrieved_chunks=retrieved,
                all_chunks=self.store.list_chunks(),
                cfg=self.cfg,
                calendar_output=calendar_output,
            )
        except Exception as exc:
            error_note = str(exc)
            # Safe graceful fallback to built-in grounded engine
            fallback_cfg = dict(self.cfg)
            fallback_cfg["llm_provider"] = "local_grounded"
            llm_res = generate_response(
                prompt=clean_prompt,
                retrieved_chunks=retrieved,
                all_chunks=self.store.list_chunks(),
                cfg=fallback_cfg,
                calendar_output=calendar_output,
            )
            llm_res["fallback_reason"] = error_note

        llm_ms = int((time.time() - t_llm) * 1000)
        trace.append(
            {
                "node": "llm",
                "label": "LLM Backend (%s)" % llm_res["model"],
                "detail": "Provider: %s" % llm_res["provider"] + (" (fallback)" if error_note else ""),
                "duration_ms": llm_ms,
                "active": True,
            }
        )

        total_ms = int((time.time() - t0) * 1000)
        trace.append(
            {
                "node": "response",
                "label": "Grounded Response",
                "detail": "Completed in %d ms" % total_ms,
                "duration_ms": total_ms,
                "active": True,
            }
        )

        citations = [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "section": c["section"],
                "pages": c["pages"],
                "score": c.get("score", 0.0),
                "preview": c["text"][:280] + ("..." if len(c["text"]) > 280 else ""),
                "scores_detail": c.get("scores_detail", {}),
            }
            for c in retrieved
        ]

        return {
            "answer": llm_res["text"],
            "provider": llm_res["provider"],
            "model": llm_res["model"],
            "fallback_reason": llm_res.get("fallback_reason"),
            "citations": citations,
            "calendar": calendar_output,
            "trace": trace,
            "latency_ms": total_ms,
        }
