"""Unit test — guard menu FPL (horizon bounds + freehit-horizon forbidden).

Referensi HANYA simbol SHIPPED (src/fpl_menu.py & src/chip_rebuild.py):
tanpa salinan logika, tanpa pytest (pakai stdlib unittest).

Kontrak yang dites (persis yang dijanjikan menu → tool CLI):
  1. Horizon hanya 1..19; <1 / >19 / non-angka DITOLAK → menu minta ulang
     (retry), TIDAK crash. Enter kosong → default 6.
  2. Free Hit: TIDAK boleh punya horizon. Menu (run_chip freehit) tidak
     pernah meneruskan --horizon; tool CLI --mode freehit --horizon
     → parser.error (returncode != 0).

Lingkar uji pakai GuiStdin (helper read-only), bukan subprocess live MILP —
cepat, no network, no solver.
"""
import os
import subprocess
import sys
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src")
sys.path.insert(0, SRC)
import fpl_menu as menu             # noqa: E402
from chip_rebuild import MODES      # noqa: E402

CHIP_REBUILD = os.path.join(SRC, "chip_rebuild.py")
PY = sys.executable

MIN, MAX = menu.MIN_HORIZON, menu.MAX_HORIZON   # 1 dan 19 (shipped)
assert (MIN, MAX) == (1, 19)


class _Feed:
    """Jawaban bertingkat ke input(); habis → raise StopIteration (EOF)."""

    def __init__(self, *answers):
        self._a = list(answers)

    def __call__(self, _p=""):
        if not self._a:
            raise EOFError
        return self._a.pop(0)


def _ask(answers, prompt="Horizon", default=6):
    """Jalankan _ask_horizon SHIPPED dengan feed jawaban; kembalikan nilai."""
    with mock.patch("builtins.input", _Feed(*answers)):
        return menu._ask_horizon(prompt)


def _run_freehit():
    """Jalankan run_chip SHIPPED utk mode freehit; kembalikan argv CLI yang
    dibangun (tanpa MILP — clear via monkeypatch)."""
    built = {}

    def _fake(cmd, stdin_lines=None):
        built["cmd"] = cmd
        return 0

    with mock.patch.object(menu, "_run", side_effect=_fake):
        menu.run_chip("freehit", 8089312)
    return built["cmd"]


class HorizonBoundsTest(unittest.TestCase):
    def test_valid_bounds_1_to_19_accepted(self):
        for h in (1, 6, 12, 19):
            self.assertEqual(_ask([str(h)]), h)

    def test_below_min_then_retry_accepts(self):
        self.assertEqual(_ask(["-3", "0", "7"]), 7)     # 7 valid

    def test_above_max_then_retry_accepts(self):
        self.assertEqual(_ask(["20", "55", "12"]), 12)   # 12 valid

    def test_non_numeric_then_retry_accepts(self):
        self.assertEqual(_ask(["abc", "2.5", "6"]), 6)   # 6 valid

    def test_empty_enter_uses_default_6(self):
        self.assertEqual(_ask([""]), 6)

    def test_default_horizon_constant_is_six(self):
        self.assertEqual(menu.DEFAULT_HORIZON, 6)


class FreehitForbidsHorizonTest(unittest.TestCase):
    def test_shipped_modes_include_freehit(self):
        self.assertIn("freehit", MODES)

    def test_menu_freehit_never_forwards_horizon(self):
        # Guard lapis menu: argv CAPTURED dari run_chip(freehit) TIDAK pernah
        # berisi --horizon (horizon dijaga masuk ke chip freehit = otomatis 1).
        argv = _run_freehit()
        self.assertIn("--mode", argv)
        self.assertNotIn("--horizon", argv)
        self.assertNotIn("--horizon", " ".join(argv))

    def test_cli_tool_freehit_rejects_horizon_contract(self):
        # Guard lapis CLI — DETERMINISTIK & CEPAT (<5s, TANPA spawn solver):
        # --mode freehit --horizon 6 HARUS ditolak parser.error SEBELUM MILP
        # (kontrak: freehit tidak pernah membawa horizon). rc != 0, tanpa
        # Traceback, pesan menyebut "horizon" — dan solver TIDAK dijalankan.
        proc = subprocess.run(
            [PY, CHIP_REBUILD, "--mode", "freehit", "--team-id", "8089312",
             "--horizon", "6"],
            capture_output=True, text=True, timeout=30)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertTrue("horizon" in (proc.stderr + proc.stdout).lower())


class MenuExitContractTest(unittest.TestCase):
    def test_menu_clean_quit_choice_4_no_traceback(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(SRC, "fpl_menu.py")],
            input="4\n", capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)

    def test_menu_eof_clean_exit_no_traceback(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(SRC, "fpl_menu.py")],
            input="", capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
