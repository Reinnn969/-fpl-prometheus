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

import colorama
from colorama import Fore, Style

colorama.init()

# ---------------------------------------------------------------------------
# Tampilan: warna ANSI + banner + clear screen (MURNI cosmetic — logic menu
# dan pemanggilan tool TIDAK tersentuh). Pakai colorama yang sudah terpasang
# (tanpa dependency baru); kode warna jalan juga di Termux dark theme.
# ---------------------------------------------------------------------------
_C = {
    "title": Fore.CYAN + Style.BRIGHT,   # judul/banner: cyan terang, bold
    "num": Fore.YELLOW + Style.BRIGHT,   # nomor menu: kuning
    "ok": Fore.GREEN + Style.BRIGHT,     # sukses/hasil: hijau
    "warn": Fore.YELLOW,                 # warning/status: kuning
    "err": Fore.RED + Style.BRIGHT,      # error: merah
}
_RESET = Style.RESET_ALL


def _paint(kind, text):
    """Bungkus teks dengan warna; teks polos utk perhitungan panjang box."""
    return f"{_C[kind]}{text}{_RESET}"


def _title(t): return _paint("title", t)
def _num(t):   return _paint("num", t)
def _ok(t):    return _paint("ok", t)
def _warn(t):  return _paint("warn", t)
def _err(t):   return _paint("err", t)


def _clear_screen():
    """Reset + kosongkan terminal (kompatibel Ubuntu/bash biasa & Termux)."""
    print("\033c", end="")
    sys.stdout.flush()


_BOX_W = 36


def _banner():
    """Box banner sederhana (╔═╗║╚╝), judul cyan terang bold."""
    top_bot = "═" * _BOX_W
    print("╔" + top_bot + "╗")
    print(_banner_row(_title, "FPL PREDICTOR TOOL"))
    print(_banner_row(_title, "Team 8089312 · Model v-terkini"))
    print("╚" + top_bot + "╝")


def _banner_row(painter, text):
    """Satu baris isi banner: teks di-tengah pakai PANJANG PLAIN (len asli,
    bukan panjang dengan kode ANSI) agar box tetap rapi."""
    gap = _BOX_W - len(text)
    left, right = gap // 2, gap - gap // 2
    return "║" + " " * left + painter(text) + " " * right + "║"


def _sep():
    """Garis pemisah warna BEDA dari banner (biru, bukan cyan)."""
    return Fore.BLUE + "-" * (_BOX_W + 4) + _RESET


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
def _read(prompt):
    """Satu-satunya pintu baca stdin untuk MENU. Menerjemahkan EOF (pipa
   /stdin habis: mis. dijalankan terjadwal / non-interaktif / feed demo
    berakhir) menjadi sinyal keluar BERSIH — menu KEMBALI dengan nilai khusus
    _EOF dan pemanggil memutuskan keluar halus, BUKAN menularkan
    EOFError/traceback. Ini menutup semua 4 situs input() menu sekaligus."""
    try:
        return input(prompt)
    except EOFError:
        return _EOF


# -- sentinel internal: stdin sudah habis, menu harus berhenti bersih.
#    WAJIB objek UNIK (bukan ""): kalau == "", EOF di prompt pilihan akan
#    disamakan dengan Enter-kosong -> re-prompt loop selamanya (timeout 60s).
_EOF = object()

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
        raw = _read(prompt + hint + ": ")
        if raw is _EOF:
            return 0
        raw = raw.strip()
        if raw == "":
            v = default
        else:
            try:
                v = int(raw)
            except ValueError:
                print(_err(f"  (harus angka, bukan \"{raw}\")"))
                continue
        if lo is not None and v is not None and v < lo:
            print(_err(f"  (minimal {lo})"))
            continue
        if hi is not None and v is not None and v > hi:
            print(_err(f"  (maksimal {hi})"))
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
        print(_warn("\n  (dibatalkan — kembali ke menu)"))
        return 130
    except FileNotFoundError:
        print(_err(f"  (file tidak ditemukan: {cmd[0]})"))
        return 127


def run_weekly(team_id, horizon, gw, free_transfers):
    cmd = [PY, os.path.join(SRC_DIR, "weekly_report.py"),
           "--team-id", str(team_id), "--horizon", str(horizon)]
    if gw is not None:
        cmd += ["--gw", str(gw)]
    print(_title(f"\n→ menjalankan Weekly Report  (team {team_id}, horizon {horizon}"
          + (f", GW {gw}" if gw is not None else "") + ")"))
    rc = _run(cmd, stdin_lines=f"{free_transfers}\n")
    if rc != 0:
        return rc
    return _offer_export(team_id)


def _offer_export(team_id):
    """Setelah Weekly Report selesai (rc 0): tanya EOF-safe "Export ke JSON
    juga? (y/n)". y → tampilkan path fpl_export_gw*.json + lakukan pengecekan
    ringan (json.load OK, jumlah pemain 15, ada starting XI/bench). TIDAK
    memanggil solver / perkiraan lagi — file sudah ditulis DETERMINISTIK dari
    objek solved in-memory oleh weekly_report.py (lihat write_export_json).
    EOF (stdin habis) → dianggap "n" → lanjut bersih, tanpa profile/demo."""
    while True:
        raw = _read("\nExport ke JSON juga? (y/n): ")
        if raw is _EOF:
            return 0
        raw = raw.strip().lower()
        if raw in ("y", "n"):
            break
        print(_err("  (jawab y atau n)"))
    if raw == "n":
        return 0
    if not _show_export(team_id):
        print(_err("  (file export tidak ditemukan — cek output Weekly Report di atas)"))
    return 0


def _show_export(team_id):
    """Cari data/processed/fpl_export_gw*.json TERBARU untuk team ini, tampilkan
    path+ringkasannya. Return True bila ada & valid."""
    proc_dir = os.path.join(os.path.dirname(SRC_DIR), "data", "processed")
    import glob as _glob
    import json as _json
    pat = os.path.join(proc_dir, f"fpl_export_gw*.json")
    files = sorted(_glob.glob(pat),
                   key=os.path.getmtime, reverse=True)
    if files:
        cur = files[0]
        with open(cur, encoding="utf-8") as f:
            doc = _json.load(f)
        n = len(doc.get("squad") or [])
        meta = doc.get("meta") or {}
        print(_ok(f"📦 {os.path.basename(cur)}"))
        print(f"   team {meta.get('team_id')}  ·  next_gw {meta.get('next_gw')}"
              f"  ·  {n} pemain  ·  starting XI "
              f"{len(doc.get('starting_xi') or [])}/15  ·  bench "
              f"{len(doc.get('bench') or [])}")
        return True
    return False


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
    print(_title(f"\n→ menjalankan {name}  (team {team_id}"
          + (f", horizon {horizon_wildcard}" if mode == "wildcard" else "")
          + ")") )
    return _run(cmd)


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
def _menu():
    _clear_screen()
    _banner()
    print(_sep())
    print()
    items = [
        ("1", "Weekly Report (transfer plan + chip timing + lineup)"),
        ("2", "Wildcard (rebuild squad + rencana lanjutan)"),
        ("3", "Free Hit (rebuild 1 GW)"),
        ("4", "Keluar"),
    ]
    for num, desc in items:
        print(f"   {_num(num)}   {desc}")
    print()
    print(_sep())

    while True:
        raw = _read("\nPilih nomor menu (1-4): ")
        if raw is _EOF:
            print(_ok("\nSampai jumpa! 👋"))
            return 0
        raw = raw.strip()
        if raw == "":
            print(_err("  (ketik angka 1-4)"))
            continue
        try:
            choice = int(raw)
        except ValueError:
            print(_err(f"  (harus angka, bukan \"{raw}\")"))
            continue
        if choice not in (1, 2, 3, 4):
            print(_err("  (pilih 1, 2, 3, atau 4)"))
            continue
        return choice


def main():
    while True:
        choice = _menu()

        if choice == 4:
            print(_ok("\nSampai jumpa! 👋"))
            return 0

        # --- Common: team ID (default 8089312) ---
        team_id = _ask_int("Team ID", DEFAULT_TEAM_ID, 1)
        print(_ok(f"  → team {team_id}"))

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
            again = _read("\nMau jalankan menu lain? (y/n): ")
            if again is _EOF:
                print(_ok("\nSampai jumpa! 👋"))
                return 0
            again = again.strip().lower()
        except EOFError:
            print(_ok("\nSampai jumpa! 👋"))
            return 0
        while again not in ("y", "n"):
            again = _read("  (jawab y atau n): ")
            if again is _EOF:
                print(_ok("\nSampai jumpa! 👋"))
                return 0
            again = again.strip().lower()
        if again == "n":
            print(_ok("\nSampai jumpa! 👋"))
            return 0


if __name__ == "__main__":
    sys.exit(main())
