/* Personalized Resume AI Agent — Interactive Frontend */
(function () {
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // Safe HTML escaping + minimal markdown rendering
  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdown(md) {
    let html = esc(md || "");
    // Code spans
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold & italic
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    const lines = html.split(/\r?\n/);
    const out = [];
    let inList = false;

    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) { out.push("</ul>"); inList = false; }
        continue;
      }
      if (line.startsWith("&gt; ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<blockquote>" + line.slice(5) + "</blockquote>");
      } else if (line.startsWith("- ")) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push("<li>" + line.slice(2) + "</li>");
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<p>" + line + "</p>");
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  // Tab navigation
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + target));
      if (target === "documents") loadDocuments();
      if (target === "calendar") loadCalendar();
    });
  });

  // Status & Diagram Sync
  function applyStatus(status) {
    const provLabels = {
      local_grounded: "Built-in Grounded",
      gemini: "Gemini (" + (status.gemini_model || "gemini") + ")",
      openai: "OpenAI (" + (status.openai_model || "gpt") + ")",
      claude: "Claude (" + (status.anthropic_model || "claude") + ")",
      custom: "Custom (" + (status.custom_model || "llm") + ")",
    };
    const llmText = provLabels[status.llm_provider] || status.llm_provider;
    $("#pill-llm").textContent = "LLM: " + llmText;
    $("#pill-db").textContent = "DB: " + status.database.backend_id.toUpperCase() + " · " + status.database.chunk_count + " chunks";
    $("#pill-cal").textContent = "Calendar: " + (status.calendar_mode === "calendly" ? "Calendly API" : "Local Demo");
    $("#cal-provider-badge").textContent = status.calendar_label;

    $("#sub-llm").textContent = llmText;
    $("#sub-rag_db").textContent = status.database.backend_id.toUpperCase() + " (" + status.database.chunk_count + " chunks)";
    $("#sub-docs").textContent = status.database.doc_count + " doc(s) indexed";
    $("#sub-calendar").textContent = status.calendar_mode === "calendly" ? "Calendly API v2" : "Local Calendar";

    // Sync settings form safely (without displaying raw secret keys)
    $("#set-provider").value = status.llm_provider;
    $("#set-gemini-model").value = status.gemini_model || "gemini-2.0-flash";
    $("#set-openai-model").value = status.openai_model || "gpt-4o-mini";
    $("#set-openai-url").value = status.openai_base_url || "https://api.openai.com/v1";
    $("#set-anthropic-model").value = status.anthropic_model || "claude-3-5-sonnet-20241022";
    $("#set-custom-url").value = status.custom_base_url || "http://localhost:11434/v1";
    $("#set-custom-model").value = status.custom_model || "llama3.1";
    $("#set-topk").value = status.top_k || 6;
    $("#set-calendly-url").value = status.calendly_event_url || "";
    $("#set-gemini-key").placeholder = status.has_gemini_key ? "Key configured (leave blank to keep)" : "AIza…";
    $("#set-openai-key").placeholder = status.has_openai_key ? "Key configured (leave blank to keep)" : "sk-…";
    $("#set-anthropic-key").placeholder = status.has_anthropic_key ? "Key configured (leave blank to keep)" : "sk-ant-…";
    $("#set-calendly-key").placeholder = status.has_calendly_key ? "Token configured (leave blank to keep)" : "Leave blank for local calendar";

    toggleProviderBoxes();

    // Render DB info panel
    const avail = status.database.available_backends || {};
    $("#db-info").innerHTML =
      "<div><strong>Active Backend:</strong> " + esc(status.database.backend_name) + "</div>" +
      "<div><strong>DB Path:</strong> <code>" + esc(status.database.db_path) + "</code></div>" +
      "<div><strong>Indexed Documents:</strong> " + status.database.doc_count + " | <strong>Chunks:</strong> " + status.database.chunk_count + "</div>" +
      "<div><strong>Available Drivers:</strong> " +
        "SQLite " + (avail.sqlite ? "✅" : "❌") + " · " +
        "DuckDB " + (avail.duckdb ? "✅" : "⚪ (optional)") + " · " +
        "ChromaDB " + (avail.chroma ? "✅" : "⚪ (optional)") +
      "</div>";
  }

  function toggleProviderBoxes() {
    const chosen = $("#set-provider").value;
    $$(".provider-box").forEach((box) => {
      box.classList.toggle("visible", box.dataset.provider === chosen);
    });
  }
  $("#set-provider").addEventListener("change", toggleProviderBoxes);

  async function loadStatus() {
    const res = await fetch("/api/status");
    const data = await res.json();
    applyStatus(data);
  }

  // Animate workflow diagram based on live trace
  function animateTrace(trace, latencyMs) {
    const nodes = ["prompt", "llm", "response", "rag_db", "calendar", "docs"];
    nodes.forEach((n) => {
      const el = $("#node-" + n);
      if (el) el.classList.remove("lit", "dim");
    });
    $$(".edge").forEach((e) => e.classList.remove("lit", "dim"));

    const map = {};
    (trace || []).forEach((step) => { map[step.node] = step; });

    const ragActive = map.rag_db && map.rag_db.active;
    const calActive = map.calendar && map.calendar.active;

    $("#node-prompt").classList.add("lit");
    $("#node-llm").classList.add("lit");
    $("#node-response").classList.add("lit");
    $("#edge-prompt-llm").classList.add("lit");
    $("#edge-llm-resp").classList.add("lit");

    if (ragActive) {
      $("#node-rag_db").classList.add("lit");
      $("#node-docs").classList.add("lit");
      $("#edge-llm-db").classList.add("lit");
      $("#edge-db-llm").classList.add("lit");
      $("#edge-docs-db").classList.add("lit");
      $("#time-rag_db").textContent = map.rag_db.duration_ms + " ms · " + map.rag_db.detail;
    } else {
      $("#node-rag_db").classList.add("dim");
      $("#node-docs").classList.add("dim");
      $("#edge-llm-db").classList.add("dim");
      $("#edge-db-llm").classList.add("dim");
      $("#edge-docs-db").classList.add("dim");
      $("#time-rag_db").textContent = "skipped";
    }

    if (calActive) {
      $("#node-calendar").classList.add("lit");
      $("#edge-llm-cal").classList.add("lit");
      $("#edge-cal-llm").classList.add("lit");
      $("#time-calendar").textContent = map.calendar.duration_ms + " ms · " + map.calendar.detail;
    } else {
      $("#node-calendar").classList.add("dim");
      $("#edge-llm-cal").classList.add("dim");
      $("#edge-cal-llm").classList.add("dim");
      $("#time-calendar").textContent = "idle";
    }

    if (map.llm) $("#time-llm").textContent = map.llm.duration_ms + " ms";
    $("#workflow-meta").textContent =
      "Last run: " + latencyMs + " ms · " +
      (ragActive ? map.rag_db.detail : "Calendar tool invoked");
  }

  // Render Retrieved Context Inspector
  function renderCitations(citations) {
    $("#context-count").textContent = (citations ? citations.length : 0) + " chunks";
    const list = $("#context-list");
    if (!citations || !citations.length) {
      list.innerHTML = '<div class="empty-state">No resume chunks needed (answered directly via Calendar Tool).</div>';
      return;
    }
    list.innerHTML = citations
      .map((c) => {
        const pct = Math.max(5, Math.min(100, Math.round((c.score || 0) * 100)));
        const d = c.scores_detail || {};
        return (
          '<div class="chunk-card">' +
            '<div class="chunk-top">' +
              '<span class="chunk-sec">' + esc(c.section) + "</span>" +
              '<span class="chunk-page">' + esc(c.pages) + "</span>" +
            "</div>" +
            '<div class="score-bar-wrap"><div class="score-bar" style="width:' + pct + '%"></div></div>' +
            '<div class="chunk-meta">Score: <strong>' + (c.score || 0).toFixed(3) + "</strong>" +
              (d.bm25 !== undefined ? " (BM25 " + d.bm25.toFixed(2) + " · TF-IDF " + d.tfidf_word.toFixed(2) + ")" : "") +
              " · " + esc(c.source) +
            "</div>" +
            '<div class="chunk-preview">' + esc(c.preview) + "</div>" +
          "</div>"
        );
      })
      .join("");
  }

  // Chat handling
  function appendMessage(role, htmlBody, metaText) {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-" + role;
    wrap.innerHTML =
      '<div class="msg-meta">' + esc(metaText) + "</div>" +
      '<div class="msg-body">' + htmlBody + "</div>";
    const container = $("#chat-messages");
    container.appendChild(wrap);
    container.scrollTop = container.scrollHeight;
    return wrap;
  }

  async function sendPrompt(promptText) {
    const clean = (promptText || "").trim();
    if (!clean) return;

    appendMessage("user", esc(clean), "You");
    const thinking = appendMessage("assistant", "<p>Searching local resume database and preparing grounded answer…</p>", "Personalized AI Agent · Running");
    $("#send-btn").disabled = true;

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: clean }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        thinking.querySelector(".msg-body").innerHTML = "<p>" + esc(data.error || "Request failed.") + "</p>";
      } else {
        let body = renderMarkdown(data.answer);
        if (data.fallback_reason) {
          body += '<div class="fallback-banner">⚠️ External LLM fallback (' + esc(data.fallback_reason) + ") — answered with Built-in Grounded RAG Engine.</div>";
        }
        thinking.querySelector(".msg-meta").textContent = data.model + " · " + data.latency_ms + " ms";
        thinking.querySelector(".msg-body").innerHTML = body;
        renderCitations(data.citations);
        animateTrace(data.trace, data.latency_ms);
        if (data.calendar) loadCalendar();
      }
    } catch (err) {
      thinking.querySelector(".msg-body").innerHTML = "<p>Network error: " + esc(err.message) + "</p>";
    } finally {
      $("#send-btn").disabled = false;
      $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
    }
  }

  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("#chat-input");
    const val = inp.value;
    inp.value = "";
    sendPrompt(val);
  });

  $$(".chip").forEach((chip) => {
    chip.addEventListener("click", () => sendPrompt(chip.dataset.q));
  });

  // Documents tab
  async function loadDocuments() {
    const res = await fetch("/api/documents");
    const data = await res.json();
    const docList = $("#doc-list");
    docList.innerHTML = data.documents
      .map((d) => {
        const isPrimary = d.source === "M_Jaqulin_Simran_Resume.md";
        return (
          '<div class="doc-item">' +
            "<div>" +
              '<div class="doc-name">' + esc(d.source) + (isPrimary ? " (Primary)" : "") + "</div>" +
              '<div class="doc-sub">' + esc(d.doc_title) + " · " + d.page_count + " page(s) · " + d.chunks + " chunks</div>" +
            "</div>" +
            (isPrimary
              ? '<span class="badge">Protected</span>'
              : '<button class="btn btn-danger btn-sm" data-del-doc="' + esc(d.source) + '">Remove</button>') +
          "</div>"
        );
      })
      .join("");

    docList.querySelectorAll("[data-del-doc]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/api/documents/" + encodeURIComponent(btn.dataset.delDoc), { method: "DELETE" });
        await loadDocuments();
        await loadStatus();
      });
    });

    $("#total-chunks-badge").textContent = data.chunks.length + " chunks";
    $("#all-chunks-list").innerHTML = data.chunks
      .map(
        (c) =>
          '<div class="chunk-card">' +
            '<div class="chunk-top"><span class="chunk-sec">' + esc(c.section) + '</span><span class="chunk-page">' + esc(c.pages) + "</span></div>" +
            '<div class="chunk-meta"><code>' + esc(c.chunk_id) + "</code></div>" +
            '<div class="chunk-preview">' + esc(c.text) + "</div>" +
          "</div>"
      )
      .join("");
  }

  $("#reindex-btn").addEventListener("click", async () => {
    await fetch("/api/documents/reindex", { method: "POST" });
    await loadDocuments();
    await loadStatus();
  });

  $("#upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = $("#upload-file");
    if (!fileInput.files.length) return;
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    const msg = $("#upload-msg");
    msg.className = "inline-msg";
    msg.textContent = "Uploading and indexing…";

    const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (res.ok) {
      msg.className = "inline-msg ok";
      msg.textContent = "Indexed " + data.filename + " (" + data.database.chunk_count + " total chunks).";
      fileInput.value = "";
      await loadDocuments();
      await loadStatus();
    } else {
      msg.className = "inline-msg err";
      msg.textContent = data.error || "Upload failed.";
    }
  });

  // Calendar tab
  async function loadCalendar() {
    const [avRes, bkRes] = await Promise.all([
      fetch("/api/calendar/availability"),
      fetch("/api/calendar/bookings"),
    ]);
    const avData = await avRes.json();
    const bkData = await bkRes.json();

    const availEl = $("#availability-list");
    let html = "";
    if (avData.calendly_warning) {
      html += '<div class="fallback-banner">' + esc(avData.calendly_warning) + "</div>";
    }
    html += (avData.availability || [])
      .map(
        (day) =>
          '<div class="avail-day">' +
            "<strong>" + esc(day.label) + "</strong> <span class='doc-sub'>(" + esc(day.date) + ")</span>" +
            '<div class="slots-wrap">' +
              (day.slots.length
                ? day.slots.map((s) => '<button type="button" class="slot-btn" data-date="' + esc(day.date) + '" data-slot="' + esc(s) + '">' + esc(s) + "</button>").join("")
                : "<span class='doc-sub'>Fully booked</span>") +
            "</div>" +
          "</div>"
      )
      .join("");
    availEl.innerHTML = html || '<div class="empty-state">No open slots available.</div>';

    availEl.querySelectorAll(".slot-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#book-date").value = btn.dataset.date;
        const sel = $("#book-time");
        const exists = Array.from(sel.options).some((o) => o.value === btn.dataset.slot);
        if (!exists) {
          const opt = document.createElement("option");
          opt.value = btn.dataset.slot;
          opt.textContent = btn.dataset.slot;
          sel.appendChild(opt);
        }
        sel.value = btn.dataset.slot;
      });
    });

    if (!$("#book-date").value && avData.availability && avData.availability.length) {
      $("#book-date").value = avData.availability[0].date;
    }

    const bkEl = $("#bookings-list");
    if (!bkData.bookings || !bkData.bookings.length) {
      bkEl.innerHTML = '<div class="empty-state">No scheduled interviews yet.</div>';
    } else {
      bkEl.innerHTML = bkData.bookings
        .map(
          (b) =>
            '<div class="booking-item">' +
              "<div>" +
                '<div class="doc-name">' + esc(b.title) + " <code>" + esc(b.booking_id) + "</code></div>" +
                '<div class="doc-sub">' + esc(b.date) + " · " + esc(b.time_slot) + " (" + b.duration_minutes + " min) · " + esc(b.attendee_name || "Guest") + "</div>" +
              "</div>" +
              '<button class="btn btn-danger btn-sm" data-cancel-id="' + esc(b.booking_id) + '">Cancel</button>' +
            "</div>"
        )
        .join("");
      bkEl.querySelectorAll("[data-cancel-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await fetch("/api/calendar/bookings/" + encodeURIComponent(btn.dataset.cancelId), { method: "DELETE" });
          loadCalendar();
        });
      });
    }
  }

  $("#booking-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("#booking-msg");
    msg.className = "inline-msg";
    const payload = {
      date: $("#book-date").value,
      time_slot: $("#book-time").value,
      title: $("#book-title").value,
      attendee_name: $("#book-name").value || "Hiring Manager",
      attendee_email: $("#book-email").value,
      duration_minutes: 30,
    };
    const res = await fetch("/api/calendar/book", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      msg.className = "inline-msg ok";
      msg.textContent = data.requires_external_confirmation
        ? data.message
        : "Booked! ID: " + data.booking.booking_id + " (" + data.booking.date + " at " + data.booking.time_slot + ")";
      loadCalendar();
    } else {
      msg.className = "inline-msg err";
      msg.textContent = data.error || "Could not create booking.";
    }
  });

  // Settings form
  $("#settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const secretVal = (id) => ($(id).value.trim() ? $(id).value.trim() : "__UNCHANGED__");
    const payload = {
      llm_provider: $("#set-provider").value,
      gemini_api_key: secretVal("#set-gemini-key"),
      gemini_model: $("#set-gemini-model").value.trim(),
      openai_api_key: secretVal("#set-openai-key"),
      openai_model: $("#set-openai-model").value.trim(),
      openai_base_url: $("#set-openai-url").value.trim(),
      anthropic_api_key: secretVal("#set-anthropic-key"),
      anthropic_model: $("#set-anthropic-model").value.trim(),
      custom_base_url: $("#set-custom-url").value.trim(),
      custom_model: $("#set-custom-model").value.trim(),
      custom_api_key: secretVal("#set-custom-key"),
      top_k: parseInt($("#set-topk").value, 10) || 6,
      calendly_api_key: secretVal("#set-calendly-key"),
      calendly_event_url: $("#set-calendly-url").value.trim(),
    };
    const msg = $("#settings-msg");
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      applyStatus(data.status);
      msg.className = "inline-msg ok";
      msg.textContent = "Settings updated for active session.";
      // Clear password inputs after saving
      ["#set-gemini-key", "#set-openai-key", "#set-anthropic-key", "#set-custom-key", "#set-calendly-key"].forEach((id) => ($(id).value = ""));
    } else {
      msg.className = "inline-msg err";
      msg.textContent = "Failed to save settings.";
    }
  });

  // Boot
  loadStatus();
})();
