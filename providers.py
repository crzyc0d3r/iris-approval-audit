"""Optional clients for managed session memory and model inference."""

import hashlib
import json
import os
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

import requests


OWNER = "iris-approval-audit-v1"
DECISIONS = ["approved", "blocked", "unknown"]


class ProviderError(RuntimeError):
    """A provider failure that can be displayed without exposing its credentials."""


def _required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ProviderError(f"Set {name} before using live mode.")
    return value


def _endpoint(value):
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ProviderError("Configure a plain HTTPS service endpoint.")
    return value.rstrip("/")


def _request(service, method, url, key, payload=None, *, missing_ok=False):
    try:
        response = requests.request(
            method, url, headers={"Authorization": f"Bearer {key}"},
            json=payload, timeout=(8, 90), allow_redirects=False,
        )
    except requests.RequestException:
        raise ProviderError(f"Could not reach {service}. Check the endpoint and network.") from None
    if missing_ok and response.status_code == 404:
        return None
    if not 200 <= response.status_code < 300:
        raise ProviderError(f"{service} returned HTTP {response.status_code}.")
    try:
        result = response.json()
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise ProviderError(f"{service} returned an invalid JSON response.")
    return result


def _session_id(label):
    return OWNER + "-" + hashlib.sha256(label.encode()).hexdigest()[:24]


class IrisStore:
    def __init__(self):
        base = _endpoint(_required("IRIS_AGENT_MEMORY_URL"))
        store = quote(_required("IRIS_AGENT_MEMORY_STORE_ID"), safe="")
        self.base = f"{base}/iris/data/v1/agent-memory/stores/{store}"
        self.key = _required("IRIS_AGENT_MEMORY_API_KEY")

    def _call(self, method, path, body=None, *, missing_ok=False):
        return _request("Redis Iris", method, self.base + path, self.key, body, missing_ok=missing_ok)

    def _transcript(self, sid, *, seed_size=None):
        data = self._call("GET", f"/sessions/{sid}?includeSummarisedEvents=true", missing_ok=True)
        if data is None:
            if seed_size is not None:
                return []
            raise ProviderError("A fixture session is missing or expired. Seed the corpus first.")
        if data.get("ownerId") != OWNER or data.get("sessionId") != sid:
            raise ProviderError("Iris returned a session outside the fixture owner or dataset.")
        events = data.get("events")
        if not isinstance(events, list) or not events:
            raise ProviderError("The original session events are unavailable. Check retention and summarization.")
        try:
            events = sorted(events, key=lambda event: event["metadata"]["index"])
            expected = events[0]["metadata"]["count"]
            if seed_size is not None and expected != seed_size:
                raise ValueError
            texts = []
            for index, event in enumerate(events):
                meta = event["metadata"]
                if (meta["index"] != index or meta["count"] != expected
                        or event["sessionId"] != sid or event["actorId"] != OWNER
                        or len(event["content"]) != 1):
                    raise ValueError
                texts.append(event["content"][0]["text"])
            if (len(texts) > expected or (seed_size is None and len(texts) != expected)
                    or not all(isinstance(text, str) and text for text in texts)):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("The fixture transcript is incomplete or has unexpected events.") from None
        return texts

    def seed(self, sessions: dict[str, list[str]]):
        """Resume partial uploads by comparing stored originals and using stable event keys."""
        for label, texts in sessions.items():
            sid = _session_id(label)
            stored = self._transcript(sid, seed_size=len(texts))
            if stored != texts[:len(stored)]:
                raise ProviderError("A seeded session differs from this fixture. Use a fresh demo store.")
            for index in range(len(stored), len(texts)):
                payload = {
                    "actorId": OWNER, "role": "USER", "createdAt": datetime.now(timezone.utc).isoformat(),
                    "idempotencyKey": f"{sid}-{index}",
                    "metadata": {"index": index, "count": len(texts)},
                    "content": [{"text": texts[index]}],
                }
                try:
                    self._call("POST", f"/sessions/{sid}/events", payload)
                except ProviderError:
                    # A concurrent seed or timed-out write can already have saved this event.
                    confirmed = self._transcript(sid, seed_size=len(texts))
                    if len(confirmed) <= index or confirmed != texts[:len(confirmed)]:
                        raise

    def _memories(self, question=None):
        body = {"filter": {"ownerId": {"eq": OWNER}}, "limit": 100}
        if question:
            body.update(query=question, limit=3)
        seen_cursors = set()
        while True:
            page = self._call("POST", "/memories/search", body)
            items = page.get("items")
            if not isinstance(items, list):
                raise ProviderError("Iris returned an invalid memory search result.")
            yield from items
            cursor = page.get("nextCursor")
            if question or not cursor:
                return
            if cursor in seen_cursors:
                raise ProviderError("Iris returned a repeated memory search cursor.")
            seen_cursors.add(cursor)
            body = {**body, "cursor": cursor}

    @staticmethod
    def _sources(memory, allowed):
        if memory.get("ownerId") != OWNER or not isinstance(memory.get("text"), str):
            return []
        source_ids = []
        if memory.get("sessionId"):
            source_ids.append(memory["sessionId"])
        for source in memory.get("sources") or []:
            session = source.get("session") or {}
            if source.get("kind") != "SESSION" or session.get("ownerId") != OWNER:
                return []
            source_ids.append(session.get("sessionId"))
        if not source_ids or any(sid not in allowed for sid in source_ids):
            return []
        return list(dict.fromkeys(source_ids))

    def contexts(self, question: str, session_ids: list[str]) -> dict[str, list[str]]:
        transcripts = {sid: self._transcript(sid) for sid in map(_session_id, session_ids)}
        facts = [record["text"] for record in self._memories() if self._sources(record, transcripts)]
        if not facts:
            raise ProviderError("No extracted fixture memories yet. Wait for Iris extraction and retry.")
        linked = []
        selected = {}
        for record in self._memories(question):
            sources = self._sources(record, transcripts)
            if sources:
                linked.append(record["text"])
                selected.update(dict.fromkeys(sources))
        for sid in selected:
            linked.extend(transcripts[sid])
        return {"facts": facts, "history": [text for items in transcripts.values() for text in items], "linked": linked}


def openrouter_answer(messages: list[dict]) -> tuple[dict, int]:
    schema = {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": DECISIONS},
            "quotes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["decision", "quotes"], "additionalProperties": False,
    }
    base = _endpoint(os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    result = _request("OpenRouter", "POST", base + "/chat/completions", _required("OPENROUTER_API_KEY"), {
        "model": os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"), "messages": messages,
        "temperature": 0, "provider": {"require_parameters": True},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "audit_decision", "strict": True, "schema": schema,
        }},
    })
    try:
        answer = json.loads(result["choices"][0]["message"]["content"])
        count = result["usage"]["prompt_tokens"]
        if (answer["decision"] not in DECISIONS or not isinstance(answer["quotes"], list)
                or not all(isinstance(q, str) and q.strip() for q in answer["quotes"])
                or type(count) is not int or count <= 0):
            raise ValueError
    except (KeyError, TypeError, IndexError, ValueError):
        raise ProviderError("OpenRouter omitted a valid decision, quotes, or prompt-token count.") from None
    return answer, count
