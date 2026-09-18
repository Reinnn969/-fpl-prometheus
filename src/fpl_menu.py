#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fpl_menu.py — Menu interaktif untuk semua tool FPL.

Satu titik masuk (menu ke menu, bukan flag CLI): pilih tool, ketik/kosongkan
param-parameter, tool YANG SUDAH ADA dipanggil apa adanya via subprocess
(dengan argumen/gin jawaban yang sudah tervalidasi) — TIDAK ada logika solver
yang ditulis ulang di sini.

  MENU
    1. Weekly Report   -> src/weekly_report.py (transfer plan + chip timing + lineup)
    2. Wildcard        -> src/chip_rebuild.py --mode wildcard (rebuild squad + lanjutan)
    3. Free Hit        -> src/chip_rebuild.py --mode freehit  (rebuild 1 GW; horizon
                          OTOMATIS 1, tidak ditanya)
    4. Keluar

Default team 8089312; Horizon default 6 (Weekly/Wildcard); GW hanya untuk
Weekly (kosongkan = follow next_gw auto). Setiap jawaban kosong (Enter)
memakai default; jawaban non-angka / di luar jangkauan diminta ulang, tidak
pernah crash.

Dijalankan: python3 src/fpl_menu.py (di dalam proot Ubuntu).
"""

import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Defaults / bounds
# ---------------------------------------------------------------------------
DEFAULT_TEAM_ID = 8089312
DEFAULT_HORIZON = 6
MIN_HORIZON = 1
MAX_HORIZON = 19
# Weekly Report member 1 dari pipeline ini: free transfers WAJIB dijawab tiap
# run oleh weekly_report (ask_free_transfers baca stdin). Kami teruskan nilai
# yang diketik; kosongkan -> default 2 (nilai representatif; angka pastinya
# tergantung hitungan transfer kamu, lihat gw). Ini bukan bagian menu utama
# (Weekly Report mensyaratkannya secara internal), jadi ditanya di sini agar
# "Enter semua" tetap jalan mulus.
DEFAULT_FREE_TRANSFERS = 2

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


# ---------------------------------------------------------------------------
# Validators (retry-on-bad-input, no crash / no raw int() NameError)
# ---------------------------------------------------------------------------
def _ask_int(prompt, default, lo=None, hi=None):
    """Ask for an int, returning <default> when the user hits Enter empty.
    Lo/hi given -> range checked; bad input re-asked until valid."""
    if default is not None:
        dflt = str(default)
        hint = f" (Enter untuk default {default})"
    else:
        dflt = ""
        hint = ""
    while True:
        raw = input(prompt + hint + ": ").strip()
        if raw == "":
            v = default
        else:
            try:
                v = int(raw)
            except ValueError:
                print(f"  (harus angka, bukan \"{raw}\")")
                continue
        if lo is not None and v is not None and v < lo:
            print(f"  (minimal {lo})")
            continue
        if hi is not None and v is not None and v > hi:
            print(f"  (maksimal {hi})")
            continue
        return v


def _ask_horizon(prompt="Horizon"):
    """Horizon men — auto default 6, kisaran 1..19 (jumlah GW dalam satu
    musim FPL; melampaui itu tidak masuk akal untuk MILP multi-GW)."""
    return _ask_int(prompt, DEFAULT_HORIZON, MIN_HORIZON, MAX_HORIZON)


# ---------------------------------------------------------------------------
# Tool runners — PURELY reuse the shipped scripts via subprocess, forwarding
# the typed/default params. No solver / forecast logic lives here.
# ---------------------------------------------------------------------------
def _run(cmd, stdin_lines=None):
    """Run a tool as an external process. stdin_lines (if any) are fed on its
    stdin so interactive tools (weekly_report's free-transfers count) keep
    working exactly as before. Exit code is OUR contract with the menu."""
    try:
        proc = subprocess.run(
            cmd, input=stdin_lines, text=True,
            stdout=sys.stdout, stderr=sys.stderr)
        return proc.returncode
    except KeyboardInterrupt:
        print("\n  (dibatalkan — kembali ke menu)")
        return 130
    except FileNotFoundError:
        print(f"  (file tidak ditemukan: {cmd[0]})")
        return 127


def run_weekly(team_id, horizon, gw, free_transfers):
    cmd = [PY, os.path.join(SRC_DIR, "weekly_report.py"),
           "--team-id", str(team_id), "--horizon", str(horizon)]
    if gw is not None:
        cmd += ["--gw", str(gw)]
    print(f"\n→ menjalankan Weekly Report  (team {team_id}, horizon {horizon}"
          + (f", GW {gw}" if gw is not None else "") + ")")
    return _run(cmd, stdin_lines=f"{free_transfers}\n")


def run_chip(mode, team_id, horizon_wildcard=None, gw=None):
    """Share chip_rebuild.py's --mode wildcard|freehit. wildcard: --horizon
    yang dipilih user (default 6). freehit: horizon FORBIDDEN (chip ini
    otomatis 1 GW) — tidak pernah mengirim --horizon."""
    cmd = [PY, os.path.join(SRC_DIR, "chip_rebuild.py"),
           "--mode", mode, "--team-id", str(team_id)]
    if mode == "wildcard":
        cmd += ["--horizon", str(horizon_wildcard)]
    if gw is not None:
        cmd += ["--gw", str(gw)]
    name = "WILDCARD" if mode == "wildcard" else "FREE HIT"
    print(f"\n→ menjalankan {name}  (team {team_id}"
          + (f", horizon {horizon_wildcard}" if mode == "wildcard" else "")
          + ")" )
    return _run(cmd)


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
def _menu():
    print("\n" + "=" * 60)
    print("  MENU TOOL FPL  (proot Ubuntu)")
    print("=" * 60)
    print("  1. Weekly Report (transfer plan + chip timing + lineup)")
    print("  2. Wildcard (rebuild squad + rencana lanjutan)")
    print("  3. Free Hit (rebuild 1 GW)")
    print("  4. Keluar")

    while True:
        raw = input("\nPilih nomor menu (1-4): ").strip()
        if raw == "":
            print("  (ketik angka 1-4)")
            continue
        try:
            choice = int(raw)
        except ValueError:
            print(f"  (harus angka, bukan \"{raw}\")")
            continue
        if choice not in (1, 2, 3, 4):
            print("  (pilih 1, 2, 3, atau 4)")
            continue
        return choice


def main():
    print("Menu interaktif FPL — reuset tool yang sudah ada.\n")

    while True:
        choice = _menu()

        if choice == 4:
            print("\nSampai jumpa! 👋")
            return 0

        # --- Common: team ID (default 8089312) ---
        team_id = _ask_int("Team ID", DEFAULT_TEAM_ID, 1)
        print(f"  → team {team_id}")

        if choice == 1:      # Weekly Report
            horizon = _ask_horizon("Horizon")
            gw = _ask_int("GW spesifik", None, 1, 19)
            ft = _ask_int("Free transfer", DEFAULT_FREE_TRANSFERS, 0, 5)
            run_weekly(team_id, horizon, gw, ft)
        elif choice == 2:    # Wildcard
            horizon = _ask_horizon("Horizon")
            run_chip("wildcard", team_id, horizon_wildcard=horizon)
        elif choice == 3:    # Free Hit — horizon otomatis 1, TIDAK ditanya
            run_chip("freehit", team_id)

        # --- Ringkasan + ulang / keluar ---
        # EOF-safe: dalam mode non-interaktif (stdin sudah habis misal dipakai
        # lewat pipeline/scheduled), anggap jawabannya "n" → bersih keluar,
        # jangan dibiarkan Traceback (setara dengan guard crash di tool lain).
        try:
            again = input("\nMau jalankan menu lain? (y/n): ").strip().lower()
        except EOFError:
            print("\nSampai jumpa! 👋")
            return 0
        while again not in ("y", "n"):
            again = input("  (jawab y atau n): ").strip().lower()
        if again == "n":
            print("\nSampai jumpa! 👋")
            return 0


if __name__ == "__main__":
    sys.exit(main())
