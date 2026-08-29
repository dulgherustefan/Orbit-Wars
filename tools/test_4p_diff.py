"""Test DIFFERENTIAL 4p levers (tvw, hgw) — the candidate-reordering kind that isn't
inert like roi. 1v1 untouched. Measures 1st-place win% + avg rank vs a diverse field."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_ap4/main.py"
FIELD = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_spray/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]  # x4 seats = 40 games/config

CONFIGS = [
    ("baseline tvw8 hgw1", {}),
    ("tvw12",              {"AP4_TVW": "12"}),
    ("tvw16",              {"AP4_TVW": "16"}),
    ("tvw20",              {"AP4_TVW": "20"}),
    ("hgw0.5",             {"AP4_HGW": "0.5"}),
    ("hgw1.5",             {"AP4_HGW": "1.5"}),
    ("tvw16 hgw0.5",       {"AP4_TVW": "16", "AP4_HGW": "0.5"}),
]

print("config            | win%  avgRank   (40 games seat-rotated; field=holdcombo/intruder/spray)")
for name, env in CONFIGS:
    for k in ("AP4_TVW", "AP4_HGW"):
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    win, rank = iso_4p.eval_cand(CAND, FIELD, SEEDS, workers=7)
    print("%-17s | %4.0f%%  %.2f" % (name, win, rank))
