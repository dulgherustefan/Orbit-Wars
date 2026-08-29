"""Copy a bot dir, renaming its `orbit_lite` package to a UNIQUE name so two
ProducerLite-family bots never share a cached package in one game process.

Bug (2026-06-19): kaggle_environments runs both agents of a game in the same python
process. Bots that each ship an `orbit_lite` package collide in sys.modules — the
first-loaded one shadows the rest, so the opponent silently runs the wrong planner
(producerv2 vs intruder => perfect mirror). The ladder isolates agents in containers,
so faithful local play needs per-bot unique package names.

  python3 tools/namespace_bot.py <src_bot_dir> <dst_bot_dir>
  # creates bots/<dst> with package orbit_<dst> and all imports rewritten
"""
from __future__ import annotations
import os, sys, re, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def namespace_bot(src_name: str, dst_name: str) -> str:
    src = os.path.join(ROOT, "bots", src_name)
    dst = os.path.join(ROOT, "bots", dst_name)
    pkg = "ol_" + re.sub(r"[^0-9a-zA-Z_]", "_", dst_name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    # rename the package dir
    old_pkg_dir = os.path.join(dst, "orbit_lite")
    new_pkg_dir = os.path.join(dst, pkg)
    if not os.path.isdir(old_pkg_dir):
        raise SystemExit(f"{src_name} has no orbit_lite/ package")
    if os.path.exists(new_pkg_dir):
        shutil.rmtree(new_pkg_dir)
    shutil.move(old_pkg_dir, new_pkg_dir)
    # rewrite every .py (main.py + package files): orbit_lite -> pkg as a whole word
    pat = re.compile(r"\borbit_lite\b")
    for base, _dirs, files in os.walk(dst):
        if "__pycache__" in base:
            continue
        for fn in files:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(base, fn)
            with open(p) as f:
                s = f.read()
            s2 = pat.sub(pkg, s)
            if s2 != s:
                with open(p, "w") as f:
                    f.write(s2)
    # drop stale pyc
    for base, dirs, _files in os.walk(dst):
        if os.path.basename(base) == "__pycache__":
            shutil.rmtree(base, ignore_errors=True)
    return dst


if __name__ == "__main__":
    print("created", namespace_bot(sys.argv[1], sys.argv[2]), "(package ol_*)")
