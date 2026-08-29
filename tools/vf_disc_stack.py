"""Stack adjacent capture-DISCIPLINE levers on top of beta4 (the validated win).
Baseline here = beta4. Looking for a lever that ADDS a robust 3-field gain on top."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p
CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
    "A": ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"],
    "B": ["bots/ns_mid25/main.py", "bots/ns_pub_producerv2/main.py", "bots/ns_aggro2/main.py"],
    "C": ["bots/ns_pub_hellburner/main.py", "bots/ns_pub_imstronger/main.py", "bots/ns_holdgate1/main.py"],
}
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]
KEYS = ["AP4_BETA", "AP4_COH", "AP4_EFREE", "AP4_ESCALE"]
CONFIGS = [
    ("beta4 (base)",     {"AP4_BETA": "4"}),
    ("beta4 coh1.5",     {"AP4_BETA": "4", "AP4_COH": "1.5"}),
    ("beta4 coh2",       {"AP4_BETA": "4", "AP4_COH": "2"}),
    ("beta4 coh3",       {"AP4_BETA": "4", "AP4_COH": "3"}),
    ("beta4 escale8",    {"AP4_BETA": "4", "AP4_ESCALE": "8"}),
    ("beta4 efree2",     {"AP4_BETA": "4", "AP4_EFREE": "2"}),
]
def run(field, env):
    os.environ["VF_ON"] = "0"
    for k in KEYS: os.environ.pop(k, None)
    for k, v in env.items(): os.environ[k] = v
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)
if __name__ == "__main__":
    print("config         |   A win/rank  |   B win/rank  |   C win/rank  |  avg | beats beta4")
    base = None
    for name, env in CONFIGS:
        r = {fn: run(f, env) for fn, f in FIELDS.items()}
        avg = sum(r[fn][0] for fn in FIELDS) / 3
        if base is None: base = {fn: r[fn][0] for fn in FIELDS}
        nb = sum(1 for fn in FIELDS if r[fn][0] > base[fn]) if name != "beta4 (base)" else 0
        cells = "  | ".join("%4.0f%% r%.2f" % (r[fn][0], r[fn][1]) for fn in ("A","B","C"))
        print("%-14s | %s | %4.1f | %s" % (name, cells, avg, "" if name=="beta4 (base)" else f"{nb}/3"))
