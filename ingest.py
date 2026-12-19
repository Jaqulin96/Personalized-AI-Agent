"""Document ingestion and section-aware chunking for Personal Documents (RAG)."""
import json
import os
import re
from typing import Dict, List

PAGE_MARKER_RE = re.compile(r"<!--\s*Page\s*(\d+)\s*-->", re.IGNORECASE)
HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def _extract_pdf_text(file_path: str) -> str:
    """Extract text from PDF if pypdf or PyPDF2 is installed."""
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(file_path)
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                pages.append("<!-- Page %d -->\n%s" % (idx, page.extract_text() or ""))
            return "\n\n".join(pages)
        except ImportError:
            continue
    raise RuntimeError(
        "PDF parsing requires 'pypdf' (not installed in this Python 3.7 environment). "
        "Please upload a .md, .txt, or .json export, or install pypdf on Python 3.9+."
    )


def read_document_text(file_path: str) -> str:
    """Read supported personal document formats (.md, .txt, .json, .pdf)."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return _extract_pdf_text(file_path)
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    if ext == ".json":
        try:
            data = json.loads(raw)
            return json.dumps(data, indent=2, ensure_ascii=False)
        except ValueError:
            return raw
    return raw


def chunk_markdown_document(source: str, text: str, max_bullets_per_chunk: int = 5) -> List[Dict]:
    """
    Section-aware and page-aware chunker for resumes, LinkedIn profiles, and notes.

    Preserves the document title, section heading (e.g. Company + Role + Dates),
    and exact page number(s) on every chunk so downstream LLM answers can cite accurately.
    """
    lines = text.splitlines()
    doc_title = os.path.splitext(os.path.basename(source))[0].replace("_", " ")
    current_page = 1
    current_section = "Overview"
    sections = []
    current_items = []
    current_pages = set()

    def flush_section():
        if current_items:
            sections.append(
                {
                    "section": current_section,
                    "items": list(current_items),
                    "pages": sorted(current_pages) if current_pages else [current_page],
                }
            )
            current_items.clear()
            current_pages.clear()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        page_match = PAGE_MARKER_RE.search(line)
        if page_match:
            current_page = int(page_match.group(1))
            continue

        header_match = HEADER_RE.match(line)
        if header_match:
            level = len(header_match.group(1))
            title = header_match.group(2).strip()
            if level == 1:
                flush_section()
                doc_title = title
                current_section = "Header"
            else:
                flush_section()
                current_section = title
                current_pages.add(current_page)
            continue

        current_items.append((current_page, line))
        current_pages.add(current_page)

    flush_section()

    # Fallback for plain unstructured text without markdown headers
    if not sections and text.strip():
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        for i in range(0, len(paragraphs), 3):
            group = paragraphs[i : i + 3]
            sections.append(
                {
                    "section": "Section %d" % (i // 3 + 1),
                    "items": [(1, g) for g in group],
                    "pages": [1],
                }
            )

    chunks = []
    chunk_idx = 0
    for sec in sections:
        section_name = sec["section"]
        items = sec["items"]
        if not items:
            continue

        # Create a compact full-section chunk for short sections; split large roles into overlapping windows
        if len(items) <= max_bullets_per_chunk + 2:
            groups = [items]
        else:
            step = max(1, max_bullets_per_chunk - 1)  # 1-bullet overlap preserves continuity
            groups = []
            for start in range(0, len(items), step):
                group = items[start : start + max_bullets_per_chunk]
                if group:
                    groups.append(group)
                if start + max_bullets_per_chunk >= len(items):
                    break

        for part_idx, group in enumerate(groups, start=1):
            pages = sorted(set(p for p, _ in group))
            page_label = (
                "Page %d" % pages[0]
                if len(pages) == 1
                else "Pages %d-%d" % (pages[0], pages[-1])
            )
            body = "\n".join(txt for _, txt in group)
            enriched_text = "Document: %s\nSection: %s\n%s\n%s" % (
                doc_title,
                section_name,
                page_label,
                body,
            )
            chunk_idx += 1
            chunks.append(
                {
                    "chunk_id": "%s::%03d" % (os.path.basename(source), chunk_idx),
                    "source": os.path.basename(source),
                    "doc_title": doc_title,
                    "section": section_name,
                    "part": part_idx,
                    "pages": page_label,
                    "page_start": pages[0],
                    "page_end": pages[-1],
                    "text": body,
                    "enriched_text": enriched_text,
                    "keywords": _extract_metadata_tags(section_name, body),
                }
            )
    return chunks


def _extract_metadata_tags(section: str, body: str) -> str:
    """Extract lightweight normalized search hints (handles acronyms & aliases)."""
    combined = (section + " " + body).lower()
    tags = []
    aliases = [
        ("snow", "servicenow sNow cmdb"),
        ("servicenow", "snow sNow itsm"),
        ("pcc", "pc refresh"),
        ("win 10", "windows 10 win10 migration"),
        ("win 11", "windows 11 win11 migration"),
        ("b.e", "degree bachelor engineering education university"),
        ("eee", "electrical electronics engineering"),
        ("jaqie", "email contact mail"),
        ("+91", "phone mobile number contact call"),
        ("chennai", "location city address base"),
        ("edl", "enterprise data lake master data dqms"),
        ("dqms", "data quality management system edl"),
        ("pav", "physical asset verification audit"),
        ("cod", "certificate of destruction disposal e-waste"),
        ("fir", "lost stolen police report srm"),
        ("degauss", "hard disk wipe disposal e-waste data wipe"),
        ("kill disk", "data wipe disposal certificate"),
        ("kpi", "metrics reconciliation completeness active non-active"),
        ("altris", "altiris cmdb valeo"),
        ("bmc remedy", "remedy srm standard chartered wipro"),
        ("po ", "purchase order procurement"),
        ("po.", "purchase order procurement"),
        ("pan india", "india 109 locations standard chartered"),
        ("20,000", "20000 assets dxc automotive"),
        ("10000", "10,000 assets valeo inspirisys"),
        ("50000", "50,000 assets standard chartered wipro"),
        ("9+ years", "experience total years career"),
        ("trendsetter", "award honor recognition iet"),
        ("mom", "minutes of meetings"),
        ("grn", "grin finance receipt"),
        ("grin", "goods receipt finance asset id"),
    ]
    for needle, expansion in aliases:
        if needle in combined:
            tags.append(expansion)
    return " ".join(tags)


def load_all_documents(documents_dir: str) -> List[Dict]:
    """Read and chunk all supported files inside data/documents."""
    if not os.path.isdir(documents_dir):
        return []
    supported = (".md", ".txt", ".json", ".pdf")
    all_chunks = []
    for name in sorted(os.listdir(documents_dir)):
        if not name.lower().endswith(supported):
            continue
        path = os.path.join(documents_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            text = read_document_text(path)
            all_chunks.extend(chunk_markdown_document(path, text))
        except Exception as exc:
            print("[ingest] Skipped %s: %s" % (name, exc))
    return all_chunks
