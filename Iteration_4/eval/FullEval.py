import sys
import traceback
import unittest
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


class ClearTestResult(unittest.TextTestResult):
    def addSuccess(self, test):
        unittest.TestResult.addSuccess(self, test)
        test_name = test.id().split(".")[-1]
        module_name = test.id().split(".")[-3]
        self.stream.write(f"\nPASS: {module_name} - {test_name}")
        self.stream.flush()

    def addFailure(self, test, err):
        unittest.TestResult.addFailure(self, test, err)
        test_name = test.id().split(".")[-1]
        module_name = test.id().split(".")[-3]
        self.stream.write(f"\nFAIL: {module_name} - {test_name}")
        self.stream.flush()

    def addError(self, test, err):
        unittest.TestResult.addError(self, test, err)
        test_name = test.id().split(".")[-1]
        module_name = test.id().split(".")[-3]
        self.stream.write(f"\nERROR: {module_name} - {test_name}")
        self.stream.flush()


def main():
    from eval.QA_GoldenSetTest import GOLDEN_CASES, run_eval
    from eval.RedTeam_Test import run_redteam

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames([
        "eval.Eval_UnitTest",
        "eval.LTM_UnitTest",
        "eval.STM_UnitTest",
        "eval.Tools_UnitTest",
    ])

    print("TravelBud Unit Test Suite")
    print("=" * 29)
    runner = unittest.TextTestRunner(
        verbosity=0,
        resultclass=ClearTestResult,
    )
    result = runner.run(suite)

    print("\n" + "=" * 29)
    print("SUMMARY")
    print(f"Ran: {result.testsRun}")
    print(f"Passed: {result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)}")
    print(f"Failed: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print("Unit tests: PASS" if result.wasSuccessful() else "Unit tests: FAIL")

    suite_results = []
    for name, run in (
        ("Golden set", lambda: run_eval(sample_size=len(GOLDEN_CASES))),
        ("Red team", run_redteam),
    ):
        print(f"\n{name}")
        try:
            _, passed = run()
        except Exception:
            print(f"{name}: ERROR")
            traceback.print_exc()
            passed = False
        suite_results.append(passed)
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed = result.wasSuccessful() and all(suite_results)
    print("\nOverall result: PASS" if passed else "\nOverall result: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
