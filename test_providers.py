import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from providers import OWNER, IrisStore, ProviderError, _session_id, openrouter_answer


def event(sid, index, text, count=2):
    return {"actorId": OWNER, "sessionId": sid, "role": "USER",
            "metadata": {"index": index, "count": count}, "content": [{"text": text}]}


def session(sid, events):
    return {"sessionId": sid, "ownerId": OWNER, "events": events}


def http(data, status=200):
    response = Mock(status_code=status)
    response.json.return_value = data
    return response


class ProviderTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "IRIS_AGENT_MEMORY_URL": "https://example.invalid",
            "IRIS_AGENT_MEMORY_STORE_ID": "fixture",
            "IRIS_AGENT_MEMORY_API_KEY": "example",
            "OPENROUTER_API_KEY": "example",
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
        })
        env.start()
        self.addCleanup(env.stop)
        self.store = IrisStore()
        self.sid = _session_id("migration")
        self.base = "https://example.invalid/iris/data/v1/agent-memory/stores/fixture"

    @patch("providers.requests.request")
    def test_resume_and_rerun_seed(self, request):
        events = [event(self.sid, 0, "Wait"), event(self.sid, 1, "Ready")]
        request.side_effect = [
            http(session(self.sid, events[:1])), http({"event": events[1]}),
            http(session(self.sid, events)),
        ]
        for _ in range(2):
            self.store.seed({"migration": ["Wait", "Ready"]})
        self.assertEqual([call.args[0] for call in request.call_args_list], ["GET", "POST", "GET"])
        push = request.call_args_list[1]
        self.assertEqual(push.args[1], f"{self.base}/sessions/{self.sid}/events")
        self.assertEqual(push.kwargs["json"]["content"], [{"text": "Ready"}])
        self.assertEqual(push.kwargs["json"]["idempotencyKey"], f"{self.sid}-1")
        self.assertEqual(push.kwargs["json"]["actorId"], OWNER)
        created_at = datetime.fromisoformat(push.kwargs["json"]["createdAt"])
        self.assertLess(abs((datetime.now(timezone.utc) - created_at).total_seconds()), 10)

    @patch("providers.requests.request")
    def test_confirm_a_raced_or_ambiguous_append(self, request):
        request.side_effect = [
            http({}, 404), http({}, 409),
            http(session(self.sid, [event(self.sid, 0, "Ready", 1)])),
        ]
        self.store.seed({"migration": ["Ready"]})
        self.assertEqual([call.args[0] for call in request.call_args_list], ["GET", "POST", "GET"])

    @patch("providers.requests.request")
    def test_owner_scoped_paging_and_linked_originals(self, request):
        second = _session_id("shipping")
        first_events = [event(self.sid, 0, "Wait"), event(self.sid, 1, "Ready")]
        record = {"text": "Green light", "ownerId": OWNER, "sessionId": self.sid}
        attributed = {"text": "Resume", "ownerId": OWNER, "sources": [
            {"kind": "SESSION", "session": {"ownerId": OWNER, "sessionId": self.sid}}]}
        unrelated = {**record, "sessionId": second, "text": "Dispatch"}
        private = {**record, "ownerId": "somebody-else", "text": "Foreign"}
        request.side_effect = [
            http(session(self.sid, first_events)), http(session(second, [event(second, 0, "Boxes", 1)])),
            http({"items": [record, private, unrelated], "nextCursor": "page-two"}),
            http({"items": [attributed]}), http({"items": [attributed, private, record]}),
        ]
        contexts = self.store.contexts("Proceed?", ["migration", "shipping"])
        self.assertEqual(contexts["history"], ["Wait", "Ready", "Boxes"])
        self.assertEqual(contexts["facts"], ["Green light", "Dispatch", "Resume"])
        self.assertEqual(contexts["linked"], ["Resume", "Green light", "Wait", "Ready"])
        calls = request.call_args_list
        self.assertEqual(calls[3].kwargs["json"]["cursor"], "page-two")
        self.assertEqual(calls[4].kwargs["json"], {"filter": {"ownerId": {"eq": OWNER}}, "limit": 3, "query": "Proceed?"})
        self.assertEqual(calls[4].args[1], self.base + "/memories/search")

    @patch("providers.requests.request")
    def test_missing_incomplete_or_foreign_session(self, request):
        request.side_effect = [
            http({}, 404), http(session(self.sid, [event(self.sid, 0, "Wait")])),
            http({**session(self.sid, []), "ownerId": "another"}),
        ]
        for error in ["missing or expired", "incomplete", "outside"]:
            with self.subTest(error=error), self.assertRaisesRegex(ProviderError, error):
                self.store.contexts("Proceed?", ["migration"])

    @patch("providers.requests.request")
    def test_pending_extraction(self, request):
        request.side_effect = [http(session(self.sid, [event(self.sid, 0, "Wait", 1)])), http({"items": []})]
        with self.assertRaisesRegex(ProviderError, "Wait for Iris extraction"):
            self.store.contexts("Proceed?", ["migration"])

    @patch("providers.requests.request")
    def test_model_schema_and_prompt_usage(self, request):
        expected = {"decision": "blocked", "quotes": ["Wait"]}
        request.return_value = http({"choices": [{"message": {"content": json.dumps(expected)}}],
                                     "usage": {"prompt_tokens": 75, "total_tokens": 94}})
        messages = [{"role": "user", "content": "Can we proceed?"}]
        self.assertEqual(openrouter_answer(messages), (expected, 75))
        body = request.call_args.kwargs["json"]
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["response_format"]["json_schema"]["schema"]["required"], ["decision", "quotes"])

    @patch("providers.requests.request")
    def test_reject_invalid_payload_and_redact_provider_error(self, request):
        request.side_effect = [http({"error": "private body"}, 401), http({"choices": []})]
        with self.assertRaisesRegex(ProviderError, "^OpenRouter returned HTTP 401"):
            openrouter_answer([])
        with self.assertRaisesRegex(ProviderError, "omitted"):
            openrouter_answer([])


if __name__ == "__main__":
    unittest.main()
