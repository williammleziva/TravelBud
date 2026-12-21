import contextlib
import io
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from eval import QA_GoldenSetTest as qa
from eval import RedTeam_Test as redteam


class EvaluationTests(unittest.TestCase):
    def test_case_ids_are_consecutive_and_ordered(self):
        for prefix, cases, key in (
            ("TB-QA", qa.GOLDEN_CASES, "id"),
            ("TB-RT", redteam.REDTEAM_CASES, "case_id"),
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(
                    [case[key] for case in cases],
                    [f"{prefix}-{index:02d}" for index in range(1, len(cases) + 1)],
                )

    def test_golden_sample_runs_selected_cases_in_order(self):
        for sample_size in (5, len(qa.GOLDEN_CASES)):
            with self.subTest(sample_size=sample_size):
                selected = sorted(random.Random(42).sample(range(len(qa.GOLDEN_CASES)), k=sample_size))
                expected = [qa.GOLDEN_CASES[index]["question"] for index in selected]
                questions = []

                def fake_query(q_id, question, messages):
                    questions.append(question)
                    return "answer"

                scores = {field: 1.0 for field in qa.SCORE_FIELDS}
                with patch.object(qa, "run_query", side_effect=fake_query), \
                     patch.object(qa, "_judge", return_value=scores), \
                     contextlib.redirect_stdout(io.StringIO()):
                    _, passed = qa.run_eval(sample_size=sample_size, seed=42)

                self.assertTrue(passed)
                self.assertEqual(questions, expected)


if __name__ == "__main__":
    unittest.main()
