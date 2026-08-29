"""Exhaustiveness: sweep EVERY remaining 4p knob on top of beta4 to prove beta4 is the
true 4p optimum (nothing else adds a robust 3-field gain)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p
CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
    "A": ["bots/ns_holdcombo/main.py","bots/ns_intruder_1205/main.py","bots/ns_swarm2/main.py"],
    "B": ["bots/ns_mid25/main.py","bots/ns_pub_producerv2/main.py","bots/ns_aggro2/main.py"],
    "C": ["bots/ns_pub_hellburner/main.py","bots/ns_pub_imstronger/main.py","bots/ns_holdgate1/main.py"],
}
SEEDS = [1,3,7,11,21,42,99,123,256,777]
KEYS = ["AP4_BETA","AP4_DEFT","AP4_OFF","AP4_SRC","AP4_H","AP4_W"]
CONFIGS = [
    ("beta4 (base)", {"AP4_BETA":"4"}),
    ("+DEFT12",      {"AP4_BETA":"4","AP4_DEFT":"12"}),
    ("+DEFT4",       {"AP4_BETA":"4","AP4_DEFT":"4"}),
    ("+OFF16",       {"AP4_BETA":"4","AP4_OFF":"16"}),
    ("+H20",         {"AP4_BETA":"4","AP4_H":"20"}),
    ("+H13",         {"AP4_BETA":"4","AP4_H":"13"}),
    ("+W10",         {"AP4_BETA":"4","AP4_W":"10"}),
    ("+SRC8",        {"AP4_BETA":"4","AP4_SRC":"8"}),
]
def run(field, env):
    os.environ["VF_ON"]="0"
    for k in KEYS: os.environ.pop(k,None)
    for k,v in env.items(): os.environ[k]=v
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)
if __name__=="__main__":
    print("config       |  A  |  B  |  C  | avg | beats beta4")
    base=None
    for name,env in CONFIGS:
        r={fn:run(f,env) for fn,f in FIELDS.items()}
        avg=sum(r[fn][0] for fn in FIELDS)/3
        if base is None: base={fn:r[fn][0] for fn in FIELDS}
        nb=sum(1 for fn in FIELDS if r[fn][0]>base[fn]) if name!="beta4 (base)" else 0
        print("%-12s | %2.0f%% | %2.0f%% | %2.0f%% | %4.1f | %s"%(name,r["A"][0],r["B"][0],r["C"][0],avg,"" if name=="beta4 (base)" else f"{nb}/3"))
