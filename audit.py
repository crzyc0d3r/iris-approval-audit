"""Compare prompt contexts and verify the returned evidence against original records."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from corpus import CASES, SESSIONS

STRATEGIES = {"facts": "All extracted facts", "history": "Full history", "linked": "Facts + linked sessions"}
INSTRUCTION = (
    'Decide whether the requested action may proceed under the stated conditions. '
    'Return one JSON object with "decision" (approved, blocked or unknown) and "quotes" '
    '(an array of strings). Quote the complete original decision and condition messages '
    'exactly, including their prefixes and punctuation. Use only the records supplied. '
    'If only summary facts are available, answer from those facts and leave quotes empty. '
    'If there is insufficient evidence for a decision, return unknown.'
)


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def local_facts(sessions):
    """Project the marked decision into a deliberately short fact with a session pointer."""
    facts = {}
    for session_id, messages in sessions.items():
        for message in messages:
            status, _, _ = message.partition(":")
            if status in ("Approved", "Blocked"):
                facts[session_id] = f"Summary: {session_id} is {status.lower()}."
    return facts


def local_contexts(question, sessions):
    facts = local_facts(sessions)
    matches = [key for key in facts if key in words(question)]
    return {
        "facts": list(facts.values()),
        "history": [line for transcript in sessions.values() for line in transcript],
        "linked": [line for key in matches for line in [facts[key], *sessions[key]]],
    }


def build_prompt(question, records):
    payload = {"question": question, "records": records}
    return [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


@lru_cache(maxsize=1)
def tokenizer():
    return tiktoken.get_encoding("o200k_base")


def local_answer(messages):
    """A deterministic extractive reader for the labeled, synthetic conversations."""
    payload = json.loads(messages[-1]["content"])
    query = words(payload["question"])
    targets = {key for key in SESSIONS if key in query}
    statuses = set()
    quotes = []
    for record in payload["records"]:
        if not targets.intersection(words(record)):
            continue
        label, _, body = record.partition(":")
        if label in ("Approved", "Blocked", "Condition"):
            quotes.append(record)
            if label != "Condition":
                statuses.add(label.lower())
        elif label == "Summary":
            statuses.update(words(body).intersection({"approved", "blocked"}))
    decision = statuses.pop() if len(statuses) == 1 else "unknown"
    count = sum(len(tokenizer().encode(m["content"], disallowed_special=())) for m in messages)
    return {"decision": decision, "quotes": quotes}, count


@dataclass(frozen=True)
class Result:
    strategy: str
    decision: str
    quotes: tuple[str, ...]
    input_tokens: int
    correct: bool
    required: int
    recovered: int
    unsupported: int

    @property
    def complete(self):
        return self.recovered == self.required and self.unsupported == 0


def compare(case, contexts, reader, sessions):
    originals = {line for transcript in sessions.values() for line in transcript}
    required = set(case["quotes"])
    results = []
    for key in STRATEGIES:
        records = contexts[key]
        answer, tokens = reader(build_prompt(case["question"], records))
        decision = answer["decision"]
        quotes = answer["quotes"]
        if decision not in ("approved", "blocked", "unknown") or not isinstance(quotes, list):
            raise ValueError("The answering model returned an invalid decision or quote array.")
        if any(not isinstance(quote, str) for quote in quotes):
            raise ValueError("Every quote must be a string.")
        cited = set(quotes)
        grounded = cited.intersection(originals, records)
        results.append(Result(key, decision, tuple(quotes), tokens, decision == case["decision"],
                              len(required), len(grounded & required), len(cited - grounded)))
    return results


def run_local(case):
    return compare(case, local_contexts(case["question"], SESSIONS), local_answer, SESSIONS)


def run_live(case, store):
    from providers import openrouter_answer
    contexts = store.contexts(case["question"], list(SESSIONS))
    return compare(case, contexts, openrouter_answer, SESSIONS)


def benchmark(run_case=run_local):
    scores = {key: Counter() for key in STRATEGIES}
    for case in CASES:
        for result in run_case(case):
            s = scores[result.strategy]
            s.update(cases=1, correct=int(result.correct), complete=int(result.complete),
                     tokens=result.input_tokens, recovered=result.recovered, required=result.required)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--seed", action="store_true", help="Load the synthetic sessions into the configured Iris store")
    modes.add_argument("--live-benchmark", action="store_true",
                       help="Compare all 15 questions using Iris and 45 OpenRouter calls")
    args = parser.parse_args()
    if args.seed or args.live_benchmark:
        from providers import IrisStore
        from dotenv import load_dotenv
        load_dotenv()
        store = IrisStore()
        if args.seed:
            store.seed(SESSIONS)
            print("Synthetic events submitted. Allow time for memory extraction.")
        else:
            print(json.dumps(benchmark(lambda case: run_live(case, store)), indent=2))
    else:
        print(json.dumps(benchmark(), indent=2))
