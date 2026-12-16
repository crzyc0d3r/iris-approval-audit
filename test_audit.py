"""Checks for context selection, independent quote scoring and rendered comparisons."""

import unittest
from unittest.mock import Mock, patch
from streamlit.testing.v1 import AppTest

from audit import benchmark, build_prompt, compare, local_answer, local_contexts, run_live, run_local
from corpus import CASES, SESSIONS


class AuditTests(unittest.TestCase):
    def test_fixture_integrity(self):
        self.assertEqual([len(v) for v in SESSIONS.values()], [12] * 10)
        self.assertEqual(len({case["question"] for case in CASES}), 15)
        for case in CASES:
            self.assertIn(case["topic"], case["question"])
            self.assertEqual(len(set(case["quotes"])), 2)
            self.assertTrue(set(case["quotes"]).issubset(SESSIONS[case["topic"]]))

    def test_full_benchmark(self):
        for case in CASES:
            with self.subTest(question=case["question"]):
                facts, history, linked = run_local(case)
                self.assertTrue(all(result.correct for result in (facts, history, linked)))
                self.assertFalse(facts.complete)
                self.assertEqual(facts.recovered, 0)
                self.assertTrue(history.complete and linked.complete)
                self.assertLess(linked.input_tokens, history.input_tokens)
                self.assertGreater(facts.input_tokens, 0)

    def test_requires_evidence_both_in_prompt_and_original_session(self):
        case = CASES[0]
        prompts = []
        def reader(messages):
            prompts.append(messages)
            return {"decision": case["decision"], "quotes": case["quotes"] + ["made up"]}, 42
        results = compare(case, local_contexts(case["question"], SESSIONS), reader, SESSIONS)
        self.assertEqual([r.recovered for r in results], [0, 2, 2])
        self.assertEqual([r.unsupported for r in results], [3, 1, 1])
        self.assertTrue(all(r.input_tokens == 42 and not r.complete for r in results))
        self.assertTrue(all(p[0] == prompts[0][0] for p in prompts))

    @patch("providers.openrouter_answer", side_effect=local_answer)
    def test_live_benchmark_compares_each_question_across_three_contexts(self, model):
        store = Mock()
        store.contexts.side_effect = lambda question, ids: local_contexts(
            question, {sid: SESSIONS[sid] for sid in ids}
        )
        totals = benchmark(lambda case: run_live(case, store))
        self.assertEqual(store.contexts.call_count, len(CASES))
        self.assertEqual(model.call_count, 3 * len(CASES))
        self.assertEqual(totals, benchmark())

    def test_unknown_project_does_not_recall_history(self):
        contexts = local_contexts("Can the marigold migration go?", SESSIONS)
        self.assertEqual(contexts["linked"], [])
        for records in contexts.values():
            answer, _ = local_answer(build_prompt("Can the marigold migration go?", records))
            self.assertEqual(answer, {"decision": "unknown", "quotes": []})

    def test_two_conflicting_actions_are_unknown(self):
        case = CASES[0]
        topic = case["topic"]
        query = case["question"]
        records = [f"Approved: {topic} may proceed.", f"Blocked: {topic} cannot proceed."]
        result, _ = local_answer(build_prompt(query, records))
        self.assertEqual(result["decision"], "unknown")

    def test_app_selects_different_questions(self):
        app = AppTest.from_file("app.py").run()
        self.assertFalse(app.exception)
        self.assertEqual([h.value for h in app.subheader],
                         ["All extracted facts", "Full history", "Facts + linked sessions"])
        app.selectbox[0].select_index(1).run()
        self.assertFalse(app.exception)
        self.assertIn(CASES[1]["quotes"][0], [t.value for t in app.text])


if __name__ == "__main__":
    unittest.main()
