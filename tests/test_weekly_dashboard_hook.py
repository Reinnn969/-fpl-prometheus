"""weekly_report must auto-generate the html_dashboard after the JSON export,
skippable with --no-dashboard, and the CLI must accept --target-gw as an
alias of --gw. The hook is non-fatal: a broken dashboard must never cost the
already-printed transfer plan."""
import os
import subprocess
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

import weekly_report as wr  # noqa: E402


class TestDashboardHook(unittest.TestCase):
    def _call(self, no_dashboard):
        calls = []

        def fake_build(*a, **k):
            calls.append((a, k))
            return "/tmp/x"

        wr.maybe_build_dashboard("/tmp/export.json", no_dashboard=no_dashboard,
                                 team_id=8089312, league_id=1348874,
                                 build=fake_build)
        return calls

    def test_builds_by_default(self):
        calls = self._call(False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ("/tmp/export.json",))
        self.assertEqual(calls[0][1]["team_id"], 8089312)

    def test_skipped_with_no_dashboard(self):
        self.assertEqual(self._call(True), [])

    def test_never_raises(self):
        def boom(*a, **k):
            raise RuntimeError("no net")
        # must not raise; returns None
        self.assertIsNone(wr.maybe_build_dashboard(
            "/tmp/export.json", no_dashboard=False, team_id=1, league_id=1,
            build=boom))


class TestCliFlags(unittest.TestCase):
    def test_help_lists_no_dashboard_and_target_gw(self):
        out = subprocess.run(
            [sys.executable, os.path.join(SRC, "weekly_report.py"), "--help"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0)
        self.assertIn("--no-dashboard", out.stdout)
        self.assertIn("--target-gw", out.stdout)

    def test_help_lists_time_limit(self):
        """--time-limit is advertised to the user."""
        out = subprocess.run(
            [sys.executable, os.path.join(SRC, "weekly_report.py"), "--help"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0)
        self.assertIn("--time-limit", out.stdout)

    def test_help_lists_max_hit_per_gw(self):
        """--max-hit-per-gw stays available as a MANUAL override."""
        out = subprocess.run(
            [sys.executable, os.path.join(SRC, "weekly_report.py"), "--help"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0)
        self.assertIn("--max-hit-per-gw", out.stdout)

    def test_max_hit_default_is_free(self):
        """The default must be None (unconstrained), not a manager-imposed cap."""
        src = open(os.path.join(SRC, "weekly_report.py")).read()
        self.assertIn('parser.add_argument("--max-hit-per-gw", type=int, '
                      'default=None', src)
        self.assertIn('parser.add_argument("--hold", action="append", '
                      'default=[]', src)


if __name__ == "__main__":
    unittest.main()
