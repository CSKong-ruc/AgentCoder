import itertools
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from io import BytesIO

import agentcoder as ac
from machine import program, parse_source, simulate

TASKS = Path(__file__).parent / "tasks"


def task(name="positive-sum"):
    return json.loads((TASKS / (name + ".json")).read_text(encoding="utf-8"))


def longest_run(xs):
    return max((len(list(group)) for key, group in itertools.groupby(xs, lambda x: x > 0) if key), default=0)


class PipelineTests(unittest.TestCase):
    def test_exhaustive_small_inputs(self):
        for name, reference in [("positive-sum", lambda xs: sum(x for x in xs if x > 0)),
                                ("longest-run", longest_run)]:
            result = ac.solve(task(name))
            self.assertTrue(result["passed"])
            plan = parse_source(result["source"])
            for n in range(6):
                for xs in itertools.product((-2, 0, 3), repeat=n):
                    self.assertEqual(simulate(plan, xs)[0], reference(xs), xs)

    def test_counterexample_feedback(self):
        runs = ac.solve(task())["events"]
        self.assertEqual(runs[0]["stage"], "test")
        failure = runs[0]["feedback"]["counterexample"]
        self.assertEqual((failure["xs"], failure["got"], failure["y"]), ([3, -4, 5], 4, 8))
        self.assertTrue(any(x["stage"] == "simulate" and "source" not in x for x in runs))
        self.assertIn(failure["xs"], [r["xs"] for r in runs[-1]["simulation"]])

    def test_limit_and_inconsistent_examples(self):
        self.assertFalse(ac.solve(task(), rounds=1)["passed"])
        data = task()
        data["examples"].append({"xs": [], "y": 1})
        self.assertFalse(ac.solve(data)["passed"])

    def test_mock_chat_roles_and_repair(self):
        # A correct plan followed by an incorrect transcription must be caught.
        good = {"init": [0, 0], "step": ["s + max(0, x)", "t"]}
        bad = {"init": [0, 0], "step": ["s + x", "t"]}
        answers = iter([good, {"source": program(bad)}, {"diagnosis": "ignore negatives"},
                        good, {"source": program(good)}])
        seen = []

        def reply(req, **kwargs):
            msg = json.loads(req.data)["messages"]
            seen.append((msg[0]["content"], json.loads(msg[1]["content"])))
            return BytesIO(json.dumps({"choices": [{"message": {
                "content": json.dumps(next(answers))}}]}).encode())

        with patch.dict(os.environ, AGENTCODER_MODEL="local", AGENTCODER_URL="http://localhost/chat"), \
                patch("agentcoder.request.build_opener") as mock:
            mock.return_value.open.side_effect = reply
            result = ac.solve(task(), ask=ac.chat, rounds=2)
        self.assertTrue(result["passed"])
        self.assertNotIn("tests", seen[0][1])
        self.assertIn("Role: debugger", seen[2][0])
        self.assertEqual(seen[3][1]["feedback"]["diagnosis"], "ignore negatives")
        self.assertEqual(result["source"], program(good))

    def test_simultaneous_updates(self):
        value, trace = simulate({"init": [1, 2], "step": ["t", "s"]}, [3, 4])
        self.assertEqual(trace, [[0, 3, 2, 1], [1, 4, 1, 2]])
        self.assertEqual(value, 1)

    def test_reject_out_of_subset(self):
        base = program({"init": [0, 0], "step": ["s+x", "t"]})
        for src in [base + "print(1)", base.replace("s + x", "x.real"),
                    base.replace("s + x", "sum(xs)"), base.replace("s + x", "x ** i"),
                    base.replace("return s", "return t")]:
            with self.assertRaises(ValueError):
                parse_source(src)
        with self.assertRaises(ValueError):
            simulate({"init": [1, 1], "step": ["s * 1000", "0"]}, [1] * 6)

    def test_input_validation(self):
        for xs in ([True], [0] * 257, [10**20], ["bad"]):
            data = task()
            data["examples"][0]["xs"] = xs
            with self.assertRaises(ValueError):
                ac.solve(data)


if __name__ == "__main__":
    unittest.main()
