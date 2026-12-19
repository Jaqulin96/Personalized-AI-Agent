"""
Calendar tool integration matching the architecture diagram:
    LLM backend <-> Calendly API or other calendar tool

Supports:
1. Live Calendly API v2 (when CALENDLY_API_KEY is configured)
2. Local SQLite Mock Calendar (works offline out of the box for demos/testing)
"""
import datetime
import os
import re
import sqlite3
import uuid
from typing import Dict, List, Optional

import requests

CALENDLY_BASE = "https://api.calendly.com"


class CalendarTool:
    """Bidirectional calendar tool supporting Calendly API v2 + local SQLite fallback."""

    def __init__(self, sqlite_path: str, api_key: str = "", event_url: str = ""):
        self.sqlite_path = sqlite_path
        self.api_key = (api_key or "").strip()
        self.event_url = (event_url or "").strip()
        os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calendar_bookings (
                    booking_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    time_slot TEXT NOT NULL,
                    duration_minutes INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    attendee_name TEXT,
                    attendee_email TEXT,
                    notes TEXT,
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @property
    def mode(self) -> str:
        return "calendly" if self.api_key else "local_mock"

    @property
    def mode_label(self) -> str:
        return "Calendly API v2" if self.api_key else "Local Calendar (Demo Mode)"

    def update_credentials(self, api_key: str = "", event_url: str = ""):
        self.api_key = (api_key or "").strip()
        self.event_url = (event_url or "").strip()

    # ------------------------------------------------------------------
    # Intent detection helper (used by agent router)
    # ------------------------------------------------------------------
    @staticmethod
    def detect_calendar_intent(prompt: str) -> Optional[str]:
        p = (prompt or "").lower()
        cancel_words = ("cancel meeting", "cancel booking", "cancel interview", "remove booking", "delete meeting")
        if any(w in p for w in cancel_words):
            return "cancel"

        book_words = ("book ", "schedule ", "set up a call", "set up an interview", "arrange a call", "reserve a slot", "setup a meeting")
        if any(w in p for w in book_words) and any(
            k in p for k in ("interview", "call", "meeting", "slot", "chat", "sync", "time", "with jaqulin", "with her", "tomorrow", "today", "monday", "tuesday", "wednesday", "thursday", "friday", "am", "pm")
        ):
            return "book"

        list_words = ("scheduled meeting", "scheduled interview", "upcoming meeting", "upcoming interview", "my bookings", "list bookings", "show bookings", "booked slots")
        if any(w in p for w in list_words):
            return "list_bookings"

        avail_words = ("available slot", "available interview", "interview slot", "availability", "free slot", "open slot", "when is she free", "when is jaqulin free", "calendly", "calendar", "time slot")
        if any(w in p for w in avail_words):
            return "availability"

        return None

    # ------------------------------------------------------------------
    # Local Mock Calendar operations
    # ------------------------------------------------------------------
    @staticmethod
    def _default_daily_slots() -> List[str]:
        return ["10:00 AM IST", "11:30 AM IST", "02:30 PM IST", "04:00 PM IST", "05:30 PM IST"]

    def _next_business_days(self, count: int = 5) -> List[str]:
        days = []
        cursor = datetime.date.today() + datetime.timedelta(days=1)
        while len(days) < count:
            if cursor.weekday() < 5:  # Mon-Fri
                days.append(cursor.isoformat())
            cursor += datetime.timedelta(days=1)
        return days

    def get_available_slots(self, target_date: Optional[str] = None, days_ahead: int = 5) -> Dict:
        """Return open interview slots (Calendly API if configured, else local mock)."""
        if self.api_key:
            live = self._calendly_availability()
            if live.get("ok"):
                return live
            # Fall back transparently with error note if token is invalid/unreachable
            fallback = self._local_availability(target_date, days_ahead)
            fallback["calendly_warning"] = live.get("error", "Calendly API unavailable; showing local calendar.")
            return fallback
        return self._local_availability(target_date, days_ahead)

    def _local_availability(self, target_date: Optional[str] = None, days_ahead: int = 5) -> Dict:
        dates = [target_date] if target_date else self._next_business_days(days_ahead)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT date, time_slot FROM calendar_bookings WHERE status = 'confirmed'"
            ).fetchall()
        booked = set((r["date"], r["time_slot"].upper()) for r in rows)

        slots_by_date = []
        for d in dates:
            open_slots = [s for s in self._default_daily_slots() if (d, s.upper()) not in booked]
            try:
                day_label = datetime.date.fromisoformat(d).strftime("%a, %d %b %Y")
            except ValueError:
                day_label = d
            slots_by_date.append({"date": d, "label": day_label, "slots": open_slots})

        return {
            "ok": True,
            "provider": self.mode_label,
            "booking_url": self.event_url or None,
            "availability": slots_by_date,
        }

    def list_bookings(self) -> List[Dict]:
        if self.api_key:
            live = self._calendly_scheduled_events()
            if live.get("ok"):
                return live["events"]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT booking_id, date, time_slot, duration_minutes, title, attendee_name, attendee_email, notes, status, created_at FROM calendar_bookings WHERE status = 'confirmed' ORDER BY date, time_slot"
            ).fetchall()
        return [dict(r) for r in rows]

    def book_slot(
        self,
        date_str: str,
        time_slot: str,
        title: str = "Interview with M Jaqulin Simran",
        attendee_name: str = "Hiring Manager",
        attendee_email: str = "",
        duration_minutes: int = 30,
        notes: str = "",
    ) -> Dict:
        """Create a booking in local calendar (or return Calendly scheduling link if live)."""
        if self.api_key and self.event_url:
            return {
                "ok": True,
                "provider": self.mode_label,
                "requires_external_confirmation": True,
                "booking_url": self.event_url,
                "message": "To finalize a live Calendly booking, please select the slot directly on the Calendly link: %s" % self.event_url,
            }

        normalized_slot = time_slot.strip()
        if "IST" not in normalized_slot.upper():
            normalized_slot = normalized_slot + " IST"

        with self._connect() as conn:
            conflict = conn.execute(
                "SELECT booking_id FROM calendar_bookings WHERE date = ? AND UPPER(time_slot) = UPPER(?) AND status = 'confirmed'",
                (date_str, normalized_slot),
            ).fetchone()
            if conflict:
                return {
                    "ok": False,
                    "provider": self.mode_label,
                    "error": "Slot %s on %s is already booked (ID: %s)." % (normalized_slot, date_str, conflict["booking_id"]),
                }
            booking_id = "MTG-" + uuid.uuid4().hex[:6].upper()
            conn.execute(
                """
                INSERT INTO calendar_bookings
                (booking_id, date, time_slot, duration_minutes, title, attendee_name, attendee_email, notes, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'confirmed')
                """,
                (booking_id, date_str, normalized_slot, duration_minutes, title, attendee_name, attendee_email, notes),
            )
            conn.commit()
        return {
            "ok": True,
            "provider": self.mode_label,
            "booking": {
                "booking_id": booking_id,
                "date": date_str,
                "time_slot": normalized_slot,
                "duration_minutes": duration_minutes,
                "title": title,
                "attendee_name": attendee_name,
                "attendee_email": attendee_email,
                "notes": notes,
                "status": "confirmed",
            },
        }

    def cancel_booking(self, booking_id: str) -> Dict:
        bid = booking_id.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE calendar_bookings SET status = 'cancelled' WHERE UPPER(booking_id) = ? AND status = 'confirmed'",
                (bid,),
            )
            conn.commit()
        if cur.rowcount == 0:
            return {"ok": False, "error": "No active booking found with ID %s." % bid}
        return {"ok": True, "booking_id": bid, "status": "cancelled"}

    def parse_booking_request(self, prompt: str) -> Dict:
        """Best-effort natural-language extractor for date, time, and attendee from a prompt."""
        p = prompt.lower()
        today = datetime.date.today()

        # Date detection
        iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", p)
        if iso_match:
            target_date = iso_match.group(1)
        elif "tomorrow" in p:
            target_date = (today + datetime.timedelta(days=1)).isoformat()
        elif "today" in p:
            target_date = today.isoformat()
        else:
            weekday_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
            target_date = None
            for idx, name in enumerate(weekday_names):
                if name in p:
                    days_ahead = (idx - today.weekday()) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    target_date = (today + datetime.timedelta(days=days_ahead)).isoformat()
                    break
            if not target_date:
                target_date = self._next_business_days(1)[0]

        # Time detection
        time_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", p)
        if time_match:
            hr = int(time_match.group(1))
            mn = time_match.group(2) or "00"
            ampm = time_match.group(3).upper()
            time_slot = "%02d:%s %s IST" % (hr, mn, ampm)
        else:
            time_slot = "10:00 AM IST"

        # Duration detection
        dur_match = re.search(r"\b(15|30|45|60)\s*(?:min|minute)", p)
        duration = int(dur_match.group(1)) if dur_match else 30

        # Email detection
        email_match = re.search(r"[\w\.\-+]+@[\w\.\-]+\.\w+", prompt)
        email = email_match.group(0) if email_match else ""

        return {
            "date": target_date,
            "time_slot": time_slot,
            "duration_minutes": duration,
            "attendee_email": email,
            "title": "Interview with M Jaqulin Simran",
        }

    # ------------------------------------------------------------------
    # Live Calendly API v2 helpers
    # ------------------------------------------------------------------
    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": "Bearer %s" % self.api_key,
            "Content-Type": "application/json",
        }

    def _calendly_availability(self) -> Dict:
        try:
            me_resp = requests.get(CALENDLY_BASE + "/users/me", headers=self._headers(), timeout=10)
            if me_resp.status_code != 200:
                return {"ok": False, "error": "Calendly /users/me returned HTTP %d" % me_resp.status_code}
            user_uri = me_resp.json()["resource"]["uri"]

            et_resp = requests.get(
                CALENDLY_BASE + "/event_types",
                headers=self._headers(),
                params={"user": user_uri, "active": "true"},
                timeout=10,
            )
            if et_resp.status_code != 200:
                return {"ok": False, "error": "Calendly /event_types returned HTTP %d" % et_resp.status_code}
            event_types = et_resp.json().get("collection", [])
            if not event_types:
                return {"ok": False, "error": "No active Calendly event types found."}

            et = event_types[0]
            start = (datetime.datetime.utcnow() + datetime.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            end = (datetime.datetime.utcnow() + datetime.timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
            av_resp = requests.get(
                CALENDLY_BASE + "/event_type_available_times",
                headers=self._headers(),
                params={"event_type": et["uri"], "start_time": start, "end_time": end},
                timeout=10,
            )
            if av_resp.status_code != 200:
                return {"ok": False, "error": "Calendly available_times returned HTTP %d" % av_resp.status_code}

            grouped = {}
            for slot in av_resp.json().get("collection", [])[:25]:
                st = slot.get("start_time", "")
                d = st[:10]
                t = st[11:16] + " UTC"
                grouped.setdefault(d, []).append(t)

            availability = [{"date": d, "label": d, "slots": s} for d, s in sorted(grouped.items())]
            return {
                "ok": True,
                "provider": "Calendly API v2 (%s)" % et.get("name", "Event"),
                "booking_url": et.get("scheduling_url") or self.event_url,
                "availability": availability,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _calendly_scheduled_events(self) -> Dict:
        try:
            me_resp = requests.get(CALENDLY_BASE + "/users/me", headers=self._headers(), timeout=10)
            if me_resp.status_code != 200:
                return {"ok": False, "error": "Calendly /users/me returned HTTP %d" % me_resp.status_code}
            user_uri = me_resp.json()["resource"]["uri"]
            ev_resp = requests.get(
                CALENDLY_BASE + "/scheduled_events",
                headers=self._headers(),
                params={"user": user_uri, "status": "active", "count": 10},
                timeout=10,
            )
            if ev_resp.status_code != 200:
                return {"ok": False, "error": "Calendly /scheduled_events returned HTTP %d" % ev_resp.status_code}
            events = []
            for e in ev_resp.json().get("collection", []):
                events.append(
                    {
                        "booking_id": e.get("uri", "").split("/")[-1],
                        "date": e.get("start_time", "")[:10],
                        "time_slot": e.get("start_time", "")[11:16] + " UTC",
                        "duration_minutes": 30,
                        "title": e.get("name", "Calendly Meeting"),
                        "attendee_name": "",
                        "attendee_email": "",
                        "notes": e.get("uri", ""),
                        "status": e.get("status", "active"),
                    }
                )
            return {"ok": True, "events": events}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def execute_for_prompt(self, prompt: str, intent: str) -> Dict:
        """Execute a calendar tool action directly from a user prompt."""
        if intent == "availability":
            data = self.get_available_slots()
            return {"action": "get_available_slots", "result": data}
        if intent == "list_bookings":
            bookings = self.list_bookings()
            return {"action": "list_bookings", "result": {"ok": True, "provider": self.mode_label, "bookings": bookings}}
        if intent == "cancel":
            match = re.search(r"(MTG-[A-Z0-9]{6})", prompt.upper())
            if not match:
                return {
                    "action": "cancel_booking",
                    "result": {
                        "ok": False,
                        "provider": self.mode_label,
                        "error": "Please include the booking ID (for example, MTG-ABC123) to cancel a meeting.",
                    },
                }
            return {"action": "cancel_booking", "result": self.cancel_booking(match.group(1))}
        if intent == "book":
            parsed = self.parse_booking_request(prompt)
            result = self.book_slot(
                date_str=parsed["date"],
                time_slot=parsed["time_slot"],
                title=parsed["title"],
                attendee_email=parsed["attendee_email"],
                duration_minutes=parsed["duration_minutes"],
            )
            return {"action": "book_slot", "parsed": parsed, "result": result}
        return {"action": "none", "result": {"ok": False, "error": "Unsupported calendar intent."}}
