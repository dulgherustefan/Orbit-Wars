"""Test 4p-expansion PUSH variants of pv2_ap (the ELO-increasing direction) in local 4p
(which has real signal). Candidate = ns_ap4 (reads AP4_* env). Field = diverse bots.
Measures 1st-place win% + avg rank (rank 4 = eliminated/over-extended)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_ap4/main.py"
FIELD = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_spray/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123]  # x4 seats = 32 games/config

CONFIGS = [
    ("baseline roi0.5", {}),
    ("roi0.4",          {"AP4_ROI": "0.4"}),
    ("roi0.3",          {"AP4_ROI": "0.3"}),
    ("roi0.5 off18",    {"AP4_OFF": "18"}),
    ("roi0.4 off18",    {"AP4_ROI": "0.4", "AP4_OFF": "18"}),
    ("roi0.4 mins3",    {"AP4_ROI": "0.4", "AP4_MINS": "3"}),
    ("roi0.4 src8",     {"AP4_ROI": "0.4", "AP4_SRC": "8"}),
]

print("config            | win%  avgRank   (32 games, seat-rotated; field=holdcombo/intruder/spray)")
for name, env in CONFIGS:
    for k in ("AP4_ROI", "AP4_OFF", "AP4_MINS", "AP4_SRC"):
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    win, rank = iso_4p.eval_cand(CAND, FIELD, SEEDS, workers=7)
    print("%-17s | %4.0f%%  %.2f" % (name, win, rank))
