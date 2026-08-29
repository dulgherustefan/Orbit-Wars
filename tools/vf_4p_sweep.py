"""Broad 4p config sweep (VF_ON=0 ⇒ pure pv2_ap 4p + AP4_ overrides; 1v1 untouched).
A candidate is only credible if it beats baseline in BOTH fields (4p config wins have
repeatedly failed to transfer to the ladder, so single-field wins are noise)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_pv2_vf/main.py"
FIELD_A = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"]
FIELD_B = ["bots/ns_mid25/main.py", "bots/ns_pub_producerv2/main.py", "bots/ns_aggro2/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]  # x4 = 40 games/config/field

CONFIGS = [
    ("baseline roi0.5 hgeo",  {}),
    ("roi0.3",                {"AP4_ROI": "0.3"}),
    ("roi0.8",                {"AP4_ROI": "0.8"}),
    ("roi1.0",                {"AP4_ROI": "1.0"}),
    ("hgw full (hgeo off)",   {"AP4_HGEO": "0"}),
    ("hgw0 (off)",            {"AP4_HGW": "0"}),
    ("hgw2.0",                {"AP4_HGW": "2.0"}),
    ("mins6",                 {"AP4_MINS": "6"}),
    ("tvw20",                 {"AP4_TVW": "20"}),
    ("beta4",                 {"AP4_BETA": "4"}),
    ("waves10",               {"AP4_W": "10"}),
    ("roi0.8 mins6",          {"AP4_ROI": "0.8", "AP4_MINS": "6"}),
]
ALL_KEYS = ["AP4_ROI", "AP4_MINS", "AP4_BETA", "AP4_HGW", "AP4_HGEO",
            "AP4_TVW", "AP4_DEFT", "AP4_OFF", "AP4_SRC", "AP4_H", "AP4_W"]


def run(field, env):
    os.environ["VF_ON"] = "0"
    for k in ALL_KEYS:
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)


if __name__ == "__main__":
    print("config                  |  fieldA win/rank  |  fieldB win/rank  |  both>base?")
    base_a = base_b = None
    for name, env in CONFIGS:
        wa, ra = run(FIELD_A, env)
        wb, rb = run(FIELD_B, env)
        if name.startswith("baseline"):
            base_a, base_b = wa, wb
        flag = ""
        if base_a is not None and not name.startswith("baseline"):
            flag = "  <== BOTH UP" if (wa > base_a and wb > base_b) else ""
        print("%-23s | %4.0f%%  r%.2f      | %4.0f%%  r%.2f      |%s" %
              (name, wa, ra, wb, rb, flag))
