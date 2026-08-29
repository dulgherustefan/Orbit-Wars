"""Package a candidate bot dir into a Kaggle submission tarball (main.py + orbit_lite at root).

Does NOT upload — uploading requires explicit user consent (memory feedback_kaggle_submissions).

  python3 tools/package_submission.py <bot_dir_name> <out_name>
  e.g. python3 tools/package_submission.py cand_holdgate1 submission_holdgate1
"""
from __future__ import annotations
import os, sys, tarfile, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def package(bot_dir: str, out_name: str) -> str:
    src = os.path.join(ROOT, "bots", bot_dir)
    if not os.path.isfile(os.path.join(src, "main.py")):
        raise SystemExit(f"no main.py in {src}")
    if not os.path.isdir(os.path.join(src, "orbit_lite")):
        raise SystemExit(f"no orbit_lite/ in {src}")
    out = os.path.join(ROOT, "submissions", out_name + ".tar.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # exclude __pycache__ to keep it clean
    def filt(ti: tarfile.TarInfo):
        if "__pycache__" in ti.name or ti.name.endswith(".pyc"):
            return None
        return ti
    with tarfile.open(out, "w:gz") as tf:
        tf.add(os.path.join(src, "main.py"), arcname="main.py", filter=filt)
        tf.add(os.path.join(src, "orbit_lite"), arcname="orbit_lite", filter=filt)
    return out


if __name__ == "__main__":
    bot_dir, out_name = sys.argv[1], sys.argv[2]
    out = package(bot_dir, out_name)
    print("packaged", out)
    with __import__("tarfile").open(out) as tf:
        print("entries:", len(tf.getnames()), "| main.py at root:", "main.py" in tf.getnames())
