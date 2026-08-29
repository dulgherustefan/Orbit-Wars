"""Create a candidate bot dir from the PROVEN bots/mid25 base with patched config.

Injects `CONFIG_2P = replace(CONFIG_2P, **overrides2p)` (and 4p) immediately AFTER the
original CONFIG_2P/CONFIG_4P definition blocks — mid-file, well before `def agent`, so
the kaggle agent resolver still picks `agent` as the entrypoint (appending a trailing
def would shadow it). No env vars, no extra functions: this is exactly what the shipped
tarball needs (baked config on the proven planner).

  from tools.make_candidate import make_candidate
  make_candidate("cand_holdgate", {"hold_gate_weight": 0.5}, {})
"""
from __future__ import annotations
import os, shutil, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "bots", "mid25")


def _inject_after_block(src: str, cfg_name: str, overrides: dict) -> str:
    if not overrides:
        return src
    lines = src.splitlines(keepends=True)
    # find "CFG = replace(" then the line that is exactly ")\n" closing it
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith(f"{cfg_name} = replace("):
            start = i
            break
    if start is None:
        raise RuntimeError(f"{cfg_name} block not found")
    end = None
    for j in range(start + 1, len(lines)):
        if lines[j].rstrip("\n") == ")":
            end = j
            break
    if end is None:
        raise RuntimeError(f"{cfg_name} closing paren not found")
    kw = ", ".join(f"{k}={_fmt(v)}" for k, v in overrides.items())
    inject = f"{cfg_name} = replace({cfg_name}, {kw})\n"
    return "".join(lines[: end + 1]) + inject + "".join(lines[end + 1 :])


def _fmt(v):
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_fmt(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    return repr(v)


def make_candidate(name: str, ov2p: dict, ov4p: dict | None = None) -> str:
    dst = os.path.join(ROOT, "bots", name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(BASE, dst)
    mp = os.path.join(dst, "main.py")
    with open(mp) as f:
        src = f.read()
    src = _inject_after_block(src, "CONFIG_2P", ov2p or {})
    if ov4p:
        src = _inject_after_block(src, "CONFIG_4P", ov4p)
    with open(mp, "w") as f:
        f.write(src)
    return dst


if __name__ == "__main__":
    import json, sys
    name = sys.argv[1]
    ov2p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    ov4p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    print("created", make_candidate(name, ov2p, ov4p))
