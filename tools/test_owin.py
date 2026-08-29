import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p
CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
 "A": ["bots/ns_holdcombo/main.py","bots/ns_intruder_1205/main.py","bots/ns_swarm2/main.py"],
 "B": ["bots/ns_mid25/main.py","bots/ns_pub_producerv2/main.py","bots/ns_aggro2/main.py"],
 "C": ["bots/ns_pub_hellburner/main.py","bots/ns_pub_imstronger/main.py","bots/ns_holdgate1/main.py"],
}
SEEDS=[1,3,7,11,21,42,99,123,256,777]
def run(env):
    os.environ["VF_ON"]="0"; os.environ["AP4_BETA"]="4"
    os.environ.pop("AP4_OWIN",None)
    for k,v in env.items(): os.environ[k]=v
    return {fn:iso_4p.eval_cand(CAND,f,SEEDS,workers=6) for fn,f in FIELDS.items()}
if __name__=="__main__":
    print("config        |  A  |  B  |  C  | avg | beats beta4")
    base=None
    for name,env in [("beta4 (base)",{}),("owin4",{"AP4_OWIN":"4"}),("owin6",{"AP4_OWIN":"6"}),("owin8",{"AP4_OWIN":"8"})]:
        r=run(env); avg=sum(r[fn][0] for fn in r)/3
        if base is None: base={fn:r[fn][0] for fn in r}
        nb=sum(1 for fn in r if r[fn][0]>base[fn]) if name!="beta4 (base)" else 0
        print("%-13s | %2.0f%% | %2.0f%% | %2.0f%% | %4.1f | %s"%(name,r["A"][0],r["B"][0],r["C"][0],avg,"" if name=="beta4 (base)" else f"{nb}/3"))
