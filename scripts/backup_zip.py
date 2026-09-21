"""
backup_zip.py — Create a timestamped backup archive of the whole project and
cut it into the internal-storage "zip" folder.

The archive is created next to the project (/root/...), then MOVED (not
copied) into ~/storage/shared/fpl/zip/ via the centralized
utils.copy_to_storage(local_path, move=True). Older backups are never
overwritten: if fpl-predictor_backup_<date>.zip already exists (locally or in
the zip folder), a _v2, _v3 ... suffix is appended.

The original project folder is left untouched (read-only operation on it).

Usage:
    python scripts/backup_zip.py
"""

import os
import sys
import datetime
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from utils import copy_to_storage, storage_fpl_root


def _exists_local(parent, name):
    return os.path.exists(os.path.join(parent, name))


def _exists_in_zip_folder(name):
    root = storage_fpl_root()
    if root is None:
        return False
    return os.path.exists(os.path.join(root, "zip", name))


def _next_archive_name(parent, date):
    """Pick an archive name that collides with no existing backup."""
    base = f"fpl-predictor_backup_{date}.zip"
    if not _exists_local(parent, base) and not _exists_in_zip_folder(base):
        return base
    v = 2
    while True:
        cand = f"fpl-predictor_backup_{date}_v{v}.zip"
        if not _exists_local(parent, cand) and not _exists_in_zip_folder(cand):
            return cand
        v += 1


def create_archive(src_dir, archive_path):
    n = 0
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for f in sorted(files):
                p = os.path.join(root, f)
                arc = os.path.join(os.path.basename(src_dir.rstrip("/")),
                                   os.path.relpath(p, src_dir))
                z.write(p, arc)
                n += 1
    return n


def main():
    here = os.path.abspath(os.path.dirname(__file__))
    project = os.path.abspath(os.path.join(here, ".."))
    parent = os.path.dirname(project)  # e.g. /root

    date = datetime.date.today().isoformat()
    archive_name = _next_archive_name(parent, date)
    archive_path = os.path.join(parent, archive_name)

    print(f"Backing up: {project}")
    n = create_archive(project, archive_path)
    print(f"Archive created: {archive_path} ({n} files, "
          f"{os.path.getsize(archive_path):,} bytes)")

    dst = copy_to_storage(archive_path, "zip", move=True)
    if dst is None:
        print("Storage tidak tersedia — archive tetap di "
              f"{archive_path} (tidak dipindah).")


if __name__ == "__main__":
    main()