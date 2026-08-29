"""Definitive large-sample validation of HOLDcombo (the night's best config)."""
import sys, dataclasses, datetime
sys.path.insert(0, "."); sys.path.insert(0, "work")
import main as M, harness as H
import tools.vs_public as VP
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
LOG = "logs/overnight.log"


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


if __name__ == "__main__":
    log("=== FINAL VALIDATION: HOLDcombo definitive strength ===")
    seeds = list(range(18000, 18100))  # 100 fresh seeds x2 = 200 games
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=HOLD),
                        lambda: H.make_agent(cfg_1v1=BASE), seeds, mode="1v1")
    log(f"HOLDcombo vs base: {100*aw/(aw+bw+dr):.1f}%  ({aw}-{bw}-{dr}) over 200 fresh games")
    s2 = list(range(18100, 18130))
    o, p, d = VP.duel_vs_path(lambda: H.make_agent(cfg_1v1=HOLD), VP.BOT_1224, s2, "HOLDcombo vs 1224")
    log(f"HOLDcombo vs 1224(public): {100*o/(o+p+d):.0f}%  ({o}-{p}-{d})")
    log("=== FINAL VALIDATION DONE ===")
    print("DONE", flush=True)
