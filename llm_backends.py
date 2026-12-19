"""
LLM Backends matching the architecture diagram:
    LLM backend: Gemini / OpenAI / Claude API / any model (Ollama/OpenAI-compatible)
    + Built-in Grounded RAG Engine (works offline immediately with zero API keys!)

Every backend receives the SAME strict grounding system prompt enforcing that
answers come strictly from the retrieved resume/personal documents context.
"""
import re
from typing import Dict, List, Optional

import requests

STRICT_SYSTEM_PROMPT = """You are a Personalized AI Agent representing M Jaqulin Simran.
Your strict rules:
1. Answer ONLY using facts explicitly present in the Retrieved Context from the attached resume/personal documents (and Calendar Tool output when scheduling is requested).
2. NEVER invent, guess, extrapolate, or assume details not stated in the context (such as expected salary/CTC, notice period, certifications not listed, programming languages not listed, personal life details, or external trivia).
3. If the answer is NOT found in the Retrieved Context, clearly respond: "I can only answer from the attached resume, and that information is not mentioned in M Jaqulin Simran's resume."
4. Cite your sources inline using the exact section and page label from the context, e.g. [Page 1 · Skills] or [Page 2 · DXC Technologies — 2. Analyst III].
5. Keep answers concise, accurate, structured (bullet points when listing roles/skills/responsibilities), and truthful to the exact wording, numbers, dates, and tool names in the resume.
"""


def build_context_block(chunks: List[Dict]) -> str:
    if not chunks:
        return "(No relevant resume chunks retrieved.)"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            "[Chunk %d | Source: %s | %s | Section: %s | Score: %.3f]\n%s"
            % (i, c["source"], c["pages"], c["section"], c.get("score", 0.0), c["text"])
        )
    return "\n\n".join(blocks)


def _format_calendar_text(calendar_output: Optional[Dict]) -> str:
    if not calendar_output:
        return ""
    action = calendar_output.get("action")
    res = calendar_output.get("result", {})
    lines = ["Calendar Tool (%s):" % res.get("provider", "Calendar")]

    if action == "get_available_slots":
        if res.get("calendly_warning"):
            lines.append("Note: %s" % res["calendly_warning"])
        if res.get("booking_url"):
            lines.append("Scheduling link: %s" % res["booking_url"])
        for day in res.get("availability", []):
            slots = ", ".join(day.get("slots", [])) if day.get("slots") else "No open slots"
            lines.append("- **%s (%s):** %s" % (day["label"], day["date"], slots))
        lines.append("\nYou can ask me, for example: *\"Book a 30-minute interview tomorrow at 10:00 AM\"*.")
    elif action == "book_slot":
        if res.get("requires_external_confirmation"):
            lines.append(res.get("message", ""))
        elif res.get("ok"):
            b = res["booking"]
            lines.append("Confirmed your interview booking:")
            lines.append("- **Booking ID:** `%s`" % b["booking_id"])
            lines.append("- **Title:** %s" % b["title"])
            lines.append("- **Date:** %s" % b["date"])
            lines.append("- **Time:** %s (%d min)" % (b["time_slot"], b["duration_minutes"]))
            if b.get("attendee_email"):
                lines.append("- **Attendee Email:** %s" % b["attendee_email"])
            lines.append("\n*(Saved in your local calendar database. Connect a Calendly API key in Settings to sync live.)*")
        else:
            lines.append("Could not book that slot: %s" % res.get("error", "Unknown error"))
    elif action == "list_bookings":
        bookings = res.get("bookings", [])
        if not bookings:
            lines.append("There are currently no upcoming scheduled interviews.")
        else:
            lines.append("Upcoming scheduled interviews:")
            for b in bookings:
                lines.append(
                    "- `%s` — **%s** on %s at %s (%s)"
                    % (b["booking_id"], b["title"], b["date"], b["time_slot"], b["status"])
                )
    elif action == "cancel_booking":
        if res.get("ok"):
            lines.append("Cancelled booking `%s`." % res["booking_id"])
        else:
            lines.append(res.get("error", "Unable to cancel booking."))
    return "\n".join(lines)


def _compose_user_message(prompt: str, chunks: List[Dict], calendar_output: Optional[Dict]) -> str:
    parts = ["Retrieved Resume Context:\n" + build_context_block(chunks)]
    if calendar_output:
        parts.append("\nCalendar Tool Output:\n" + _format_calendar_text(calendar_output))
    parts.append("\nUser Question:\n" + prompt)
    parts.append("\nRemember: Answer strictly from the context above with inline [Page · Section] citations.")
    return "\n".join(parts)


# ------------------------------------------------------------------
# Built-in Grounded Extractive Engine (zero API key required)
# ------------------------------------------------------------------
_OUT_OF_SCOPE_PATTERNS = [
    r"\b(expected\s+salary|salary\s+expectation|current\s+ctc|expected\s+ctc|compensation|pay\s+scale|package)\b",
    r"\b(notice\s+period|joining\s+date|last\s+working\s+day|when\s+can\s+she\s+join)\b",
    r"\b(date\s+of\s+birth|\bdob\b|age|marital\s+status|married|husband|father|mother|hobbies|hobby|religion|nationality|passport|visa|linkedin\s+url|github|portfolio)\b",
    r"\b(python|java|javascript|typescript|react|angular|node\.?js|docker|kubernetes|aws|azure\s+devops|terraform|sql\s+server|machine\s+learning|c\+\+|golang|rust|ruby|php|salesforce|sap\b|workday|jira\s+admin|itil\s+cert|pmp|cissp|aws\s+cert|certified|certification)\b",
    r"\b(weather|capital\s+of|president\s+of|prime\s+minister|write\s+a\s+poem|joke|recipe|stock\s+price)\b",
]


def _check_term_present_in_corpus(term: str, all_chunks: List[Dict]) -> bool:
    t = term.lower().strip()
    return any(t in (c["section"] + " " + c["text"]).lower() for c in all_chunks)


def generate_local_grounded(
    prompt: str,
    retrieved_chunks: List[Dict],
    all_chunks: List[Dict],
    calendar_output: Optional[Dict] = None,
) -> str:
    """
    Deterministic, zero-hallucination RAG answer engine.
    Always answers strictly from retrieved chunks (or calendar tool output)
    with explicit [Page · Section] citations.
    """
    if calendar_output:
        return _format_calendar_text(calendar_output)

    q = (prompt or "").strip()
    ql = q.lower()

    # Check direct out-of-scope / ungrounded fact requests first
    for pat in _OUT_OF_SCOPE_PATTERNS:
        m = re.search(pat, ql)
        if m:
            matched_term = m.group(1)
            # Only refuse if the term genuinely does NOT appear anywhere in the resume
            # Special exception: "certification"/"certified" if resume only mentions certificates (COD/kill disk)
            if "cert" in matched_term and ("cod" in ql or "kill disk" in ql or "disposal" in ql):
                continue
            if not _check_term_present_in_corpus(matched_term, all_chunks):
                return (
                    "I can only answer from the attached resume, and **%s** is not mentioned in M Jaqulin Simran's resume.\n\n"
                    "You can ask about her **9+ years of IT Asset Management experience**, **skills & tools** (ServiceNow, BMC Remedy, SCCM, Intune, Altris, Grafana, Power BI, etc.), **education**, **contact details**, **roles/clients** (DXC Technologies, Valeo, Standard Chartered Bank), or **schedule an interview**."
                    % matched_term
                )

    def chunks_by_section(keyword: str) -> List[Dict]:
        kw = keyword.lower()
        return [c for c in all_chunks if kw in c["section"].lower()]

    def format_bullets(chunks: List[Dict], limit_lines: int = 18) -> str:
        lines = []
        seen = set()
        for c in chunks:
            cite = "[%s · %s]" % (c["pages"], c["section"])
            for raw in c["text"].splitlines():
                line = raw.strip()
                if not line or line in seen:
                    continue
                seen.add(line)
                if not line.startswith("-"):
                    line = "- " + line
                lines.append(line)
                if len(lines) >= limit_lines:
                    break
            if len(lines) >= limit_lines:
                break
        return "\n".join(lines)

    # 1. Contact details
    if any(w in ql for w in ("email", "mail id", "phone", "mobile", "number", "contact", "reach her", "call her")):
        sec = chunks_by_section("Contact Information")
        if sec:
            return (
                "**Contact Information** (from the attached resume):\n"
                + format_bullets(sec)
                + "\n\n*Source: [%s · %s]*" % (sec[0]["pages"], sec[0]["section"])
            )

    # 2. Education & awards
    if any(w in ql for w in ("education", "degree", "college", "university", "graduat", "anna university", "b.e", "eee", "award", "trendsetter", "iet")):
        sec = chunks_by_section("Education")
        if sec:
            return (
                "**Education & Recognition**:\n"
                + format_bullets(sec)
                + "\n\n*Source: [%s · %s]*" % (sec[0]["pages"], sec[0]["section"])
            )

    # 3. Full career timeline / companies / roles overview
    if any(p in ql for p in ("all roles", "career timeline", "work history", "companies", "employers", "previous jobs", "job history", "list roles", "experience summary", "where has she worked", "clients")):
        role_sections = []
        seen_sec = set()
        for c in all_chunks:
            sec = c["section"]
            if ("—" in sec) and sec not in seen_sec:
                seen_sec.add(sec)
                role_sections.append("- **%s** `[%s]`" % (sec, c["pages"]))
        synopsis = chunks_by_section("Professional Synopsis")
        header = "**Career History — M Jaqulin Simran** (9+ years of IT Asset Management experience):\n"
        if synopsis:
            header += "\n> " + synopsis[0]["text"].splitlines()[0] + " `[Page 1 · Professional Synopsis]`\n\n"
        return header + "\n".join(role_sections)

    # 4. Current / latest role
    if any(p in ql for p in ("current role", "current job", "currently working", "latest role", "present role", "current company", "what does she do now")):
        sec = chunks_by_section("4. IT Asset Management Lead")
        if sec:
            return (
                "**Current Role:** %s\n\n%s\n\n*Source: [%s · DXC Technologies]*"
                % (sec[0]["section"], format_bullets(sec, limit_lines=14), sec[0]["pages"])
            )

    # 5. Summary / about / profile / overview / total experience
    if any(p in ql for p in ("who is", "summary", "synopsis", "introduce", "tell me about", "overview", "years of experience", "how many years", "total experience", "profile")):
        syn = chunks_by_section("Professional Synopsis")
        sk = chunks_by_section("Skills")
        cur = chunks_by_section("4. IT Asset Management Lead")
        parts = ["**M Jaqulin Simran — Resume Overview**\n"]
        if syn:
            parts.append(syn[0]["text"] + " `[%s · %s]`\n" % (syn[0]["pages"], syn[0]["section"]))
        if cur:
            parts.append("**Current Position:** %s `[%s]`" % (cur[0]["section"], cur[0]["pages"]))
        parts.append("**Organizations:** DXC Technologies (Jan'20–Present), Inspirisys Systems / Valeo India (Jun'19–Dec'19), Wipro Technologies / Standard Chartered Bank (Sep'17–Mar'19) `[Pages 1–4]`")
        if sk:
            parts.append("\n**Core Skill Areas:**\n" + format_bullets(sk, limit_lines=6) + "\n`[Page 1 · Skills]`")
        return "\n".join(parts)

    # 6. Skills / tools list
    if any(p in ql for p in ("skill", "tools", "technologies", "software", "what can she use", "proficient")):
        # If asking for a specific tool, check whether it's in the resume and show where
        sk = chunks_by_section("Skills")
        if sk and any(w in ql for w in ("all skill", "skills", "list tool", "what tools", "tools she", "technical skill", "her tools")):
            return (
                "**Skills & Tools listed in the resume:**\n"
                + format_bullets(sk, limit_lines=10)
                + "\n\n*Source: [%s · %s]*" % (sk[0]["pages"], sk[0]["section"])
            )

    # 7. Check for specific low-relevance / unrelated queries
    top_score = retrieved_chunks[0]["score"] if retrieved_chunks else 0.0
    if not retrieved_chunks or top_score < 0.14:
        return (
            "I can only answer from the attached resume, and I couldn't find matching information for that question in M Jaqulin Simran's resume.\n\n"
            "Try asking about her **ITAM Lead role**, **PC Refresh Lead process**, **KPIs in Analyst III**, **financial reconciliation (Lighthouse/Pyramid/ESAA)**, **Valeo or Standard Chartered Bank experience**, **skills/tools**, **education**, or **contact details**."
        )

    # 8. Targeted extractive synthesis from top retrieved chunks (highlighting matched terms!)
    query_words = [
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9\+\-\.]{2,}", q)
        if w.lower()
        not in {
            "what", "when", "where", "which", "who", "how", "why", "does", "did",
            "is", "are", "was", "were", "the", "and", "for", "with", "from",
            "about", "her", "she", "his", "resume", "jaqulin", "simran", "tell",
            "give", "list", "show", "explain", "describe", "can", "you", "me",
            "have", "has", "any", "all", "mention", "mentioned", "experience",
            "in", "on", "of", "to", "at", "by", "as", "an",
        }
    ]

    # Collect matching bullets across top retrieved chunks (prioritize body hits & quantitative facts for "how many")
    wants_number = any(p in ql for p in ("how many", "count", "number of", "how much", "total assets", "weeks", "when"))
    matched_bullets = []
    seen = set()
    for c in retrieved_chunks[:6]:
        cite = "[%s · %s]" % (c["pages"], c["section"])
        sec_low = c["section"].lower()
        for raw in c["text"].splitlines():
            line = raw.strip().lstrip("-").strip()
            if not line or line in seen:
                continue
            seen.add(line)
            ll = line.lower()
            body_hits = sum(1 for kw in query_words if kw in ll)
            sec_hits = sum(1 for kw in query_words if kw in sec_low)
            num_bonus = 2 if (wants_number and re.search(r"\b\d[\d,]*\+?", line)) else 0
            # Prioritize bullets matching words in the bullet body itself + numeric facts
            total_hits = body_hits * 2 + min(sec_hits, 2) + num_bonus
            if body_hits > 0 or (sec_hits > 0 and num_bonus > 0) or (sec_hits >= 2):
                matched_bullets.append((total_hits, body_hits, c["score"], line, cite))

    if matched_bullets:
        matched_bullets.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        chosen = matched_bullets[:10]
        out_lines = ["Here is what M Jaqulin Simran's resume states:\n"]
        for _, _, _, line, cite in chosen:
            out_lines.append("- %s `%s`" % (line, cite))
        return "\n".join(out_lines)

    # Fallback: show the best retrieved chunks cleanly
    out_lines = ["Here is the most relevant information from M Jaqulin Simran's resume:\n"]
    for c in retrieved_chunks[:3]:
        out_lines.append("**%s** `[%s]`" % (c["section"], c["pages"]))
        for raw in c["text"].splitlines()[:5]:
            line = raw.strip()
            if line:
                out_lines.append(line if line.startswith("-") else "- " + line)
        out_lines.append("")
    return "\n".join(out_lines).strip()


# ------------------------------------------------------------------
# External LLM REST API clients (Gemini / OpenAI / Claude / Custom)
# ------------------------------------------------------------------
def call_gemini(prompt: str, chunks: List[Dict], calendar_output: Optional[Dict], cfg: Dict) -> str:
    api_key = (cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise ValueError("Gemini API key is not configured.")
    model = cfg.get("gemini_model") or "gemini-2.0-flash"
    url = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s" % (model, api_key)
    payload = {
        "system_instruction": {"parts": [{"text": STRICT_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": _compose_user_message(prompt, chunks, calendar_output)}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
    }
    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError("Gemini API error (%d): %s" % (resp.status_code, resp.text[:300]))
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def call_openai_compatible(
    prompt: str,
    chunks: List[Dict],
    calendar_output: Optional[Dict],
    base_url: str,
    api_key: str,
    model: str,
    provider_label: str = "OpenAI",
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer %s" % api_key.strip()
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {"role": "user", "content": _compose_user_message(prompt, chunks, calendar_output)},
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=45)
    if resp.status_code != 200:
        raise RuntimeError("%s API error (%d): %s" % (provider_label, resp.status_code, resp.text[:300]))
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def call_claude(prompt: str, chunks: List[Dict], calendar_output: Optional[Dict], cfg: Dict) -> str:
    api_key = (cfg.get("anthropic_api_key") or "").strip()
    if not api_key:
        raise ValueError("Anthropic Claude API key is not configured.")
    model = cfg.get("anthropic_model") or "claude-3-5-sonnet-20241022"
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 1024,
        "temperature": 0.1,
        "system": STRICT_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": _compose_user_message(prompt, chunks, calendar_output)}],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=45)
    if resp.status_code != 200:
        raise RuntimeError("Claude API error (%d): %s" % (resp.status_code, resp.text[:300]))
    data = resp.json()
    return data["content"][0]["text"].strip()


def generate_response(
    prompt: str,
    retrieved_chunks: List[Dict],
    all_chunks: List[Dict],
    cfg: Dict,
    calendar_output: Optional[Dict] = None,
) -> Dict:
    """Dispatch to the configured LLM provider with clear metadata."""
    provider = (cfg.get("llm_provider") or "local_grounded").lower()

    if provider == "gemini":
        text = call_gemini(prompt, retrieved_chunks, calendar_output, cfg)
        return {"text": text, "provider": "gemini", "model": cfg.get("gemini_model", "gemini-2.0-flash")}
    if provider == "openai":
        text = call_openai_compatible(
            prompt,
            retrieved_chunks,
            calendar_output,
            cfg.get("openai_base_url", "https://api.openai.com/v1"),
            cfg.get("openai_api_key", ""),
            cfg.get("openai_model", "gpt-4o-mini"),
            "OpenAI",
        )
        return {"text": text, "provider": "openai", "model": cfg.get("openai_model", "gpt-4o-mini")}
    if provider == "claude":
        text = call_claude(prompt, retrieved_chunks, calendar_output, cfg)
        return {"text": text, "provider": "claude", "model": cfg.get("anthropic_model", "claude-3-5-sonnet-20241022")}
    if provider == "custom":
        text = call_openai_compatible(
            prompt,
            retrieved_chunks,
            calendar_output,
            cfg.get("custom_base_url", "http://localhost:11434/v1"),
            cfg.get("custom_api_key", ""),
            cfg.get("custom_model", "llama3.1"),
            "Custom LLM",
        )
        return {"text": text, "provider": "custom", "model": cfg.get("custom_model", "llama3.1")}

    text = generate_local_grounded(prompt, retrieved_chunks, all_chunks, calendar_output)
    return {"text": text, "provider": "local_grounded", "model": "Built-in Grounded RAG Engine"}
