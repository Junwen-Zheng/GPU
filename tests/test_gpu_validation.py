import io
import unittest

from validate_gpu import run_suite


def toy_checks():
    class Checks(unittest.TestCase):
        def test_pass(self):
            self.assertEqual(2 + 2, 4)

        def test_other_pass(self):
            self.assertTrue(True)

        def test_fail(self):
            self.fail("intentional assertion failure")

        def test_error(self):
            raise RuntimeError("intentional test error")

        @unittest.skip("device unavailable")
        def test_skip(self):
            pass

        @unittest.expectedFailure
        def test_expected_failure(self):
            self.fail("known failure")

        @unittest.expectedFailure
        def test_unexpected_success(self):
            pass

        def test_subtest_failure(self):
            for value in (0, 1):
                with self.subTest(value=value):
                    self.assertEqual(value, 0)

        def test_subtest_pass(self):
            for value in (0, 1):
                with self.subTest(value=value):
                    self.assertLess(value, 2)

    return Checks


def run_case(method):
    case = toy_checks()(method)
    result = run_suite(unittest.TestSuite([case]), expected_ids=(case.id(),), stream=io.StringIO())
    return result, case.id()


class GPUValidationTests(unittest.TestCase):
    def test_success_requires_every_expected_case(self):
        checks = toy_checks()
        cases = [checks("test_pass"), checks("test_other_pass")]
        expected = tuple(case.id() for case in cases)
        result = run_suite(unittest.TestSuite(cases), expected_ids=expected, stream=io.StringIO())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["tests_run"], 2)
        self.assertCountEqual(result["passed_tests"], expected)
        self.assertEqual(set(result), {
            "status", "tests_run", "passed_tests", "failures", "errors", "skipped",
            "expected_failures", "unexpected_successes",
        })
        for field in ("failures", "errors", "skipped", "expected_failures", "unexpected_successes"):
            self.assertEqual(result[field], [])

    def test_failure_is_recorded(self):
        result, test_id = run_case("test_fail")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["tests_run"], 1)
        self.assertEqual(result["passed_tests"], [])
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["failures"][0]["test"], test_id)
        self.assertIn("intentional assertion failure", result["failures"][0]["traceback"])

    def test_error_is_recorded(self):
        result, test_id = run_case("test_error")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["passed_tests"], [])
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["test"], test_id)
        self.assertIn("RuntimeError: intentional test error", result["errors"][0]["traceback"])

    def test_skip_fails_validation(self):
        result, test_id = run_case("test_skip")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["tests_run"], 1)
        self.assertEqual(result["passed_tests"], [])
        self.assertEqual(result["skipped"], [{"test": test_id, "reason": "device unavailable"}])

    def test_expected_failure_fails_validation(self):
        result, test_id = run_case("test_expected_failure")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["passed_tests"], [])
        self.assertEqual(len(result["expected_failures"]), 1)
        self.assertEqual(result["expected_failures"][0]["test"], test_id)
        self.assertIn("known failure", result["expected_failures"][0]["traceback"])

    def test_unexpected_success_fails_validation(self):
        result, test_id = run_case("test_unexpected_success")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["passed_tests"], [])
        self.assertEqual(result["unexpected_successes"], [test_id])

    def test_failing_subtest_does_not_count_as_parent_success(self):
        result, test_id = run_case("test_subtest_failure")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["tests_run"], 1)
        self.assertNotIn(test_id, result["passed_tests"])
        self.assertEqual(len(result["failures"]), 1)
        self.assertIn(test_id, result["failures"][0]["test"])
        self.assertIn("AssertionError", result["failures"][0]["traceback"])

    def test_successful_subtests_count_parent_once(self):
        result, test_id = run_case("test_subtest_pass")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["tests_run"], 1)
        self.assertEqual(result["passed_tests"], [test_id])

    def test_nested_suite_is_checked_and_executed(self):
        checks = toy_checks()
        first, second = checks("test_pass"), checks("test_other_pass")
        suite = unittest.TestSuite([unittest.TestSuite([first]), unittest.TestSuite([second])])
        result = run_suite(suite, expected_ids=(second.id(), first.id()), stream=io.StringIO())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["tests_run"], 2)
        self.assertCountEqual(result["passed_tests"], [first.id(), second.id()])

    def test_empty_expected_ids_are_rejected(self):
        case = toy_checks()("test_pass")
        with self.assertRaises(ValueError):
            run_suite(unittest.TestSuite([case]), expected_ids=(), stream=io.StringIO())

    def test_zero_loaded_cases_are_rejected(self):
        expected = (toy_checks()("test_pass").id(),)
        with self.assertRaises(ValueError):
            run_suite(unittest.TestSuite(), expected_ids=expected, stream=io.StringIO())

    def test_missing_extra_and_duplicate_cases_are_rejected(self):
        for problem in ("missing", "extra", "duplicate_loaded", "duplicate_expected", "duplicate_both"):
            with self.subTest(problem=problem):
                checks = toy_checks()
                first, second = checks("test_pass"), checks("test_other_pass")
                cases, expected = [first, second], (first.id(), second.id())
                if problem == "missing":
                    cases = [first]
                elif problem == "extra":
                    expected = (first.id(),)
                elif problem == "duplicate_loaded":
                    cases = [first, checks("test_pass"), second]
                elif problem == "duplicate_both":
                    cases = [first, checks("test_pass"), second]
                    expected = (first.id(), first.id(), second.id())
                else:
                    expected = (first.id(), first.id(), second.id())
                with self.assertRaises(ValueError):
                    run_suite(unittest.TestSuite(cases), expected_ids=expected, stream=io.StringIO())


if __name__ == "__main__":
    unittest.main()
