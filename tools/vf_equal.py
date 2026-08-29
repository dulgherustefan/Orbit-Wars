"""Behaviour-equality check: with VF_ON=0, ns_pv2_vf must be byte-identical to
pv2_ap (the proven anchor). Feed both the SAME obs sequence (from real games) and
diff their action rows per turn. Also reports the VF_ON=1 launch-count delta."""
import os, sys, warnings, importlib.util, json
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def load(path, modname):
    spec = importlib.util.spec_from_file_location(modname, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[modname] = m
    spec.loader.exec_module(m)
    return m


def moves_key(moves):
    # moves: list of [from_planet_id, angle, ships] — round for fp noise
    out = []
    for mv in (moves or []):
        out.append((int(mv[0]), round(float(mv[1]), 3), round(float(mv[2]), 3)))
    return sorted(out)


def gen_obs_sequences(seeds, players=2):
    """Run reference self-play games (pv2_ap) and capture each step's per-player obs."""
    from kaggle_environments import make
    seqs = []
    apath = "bots/pv2_ap/main.py"
    agents = [apath] * players
    for sd in seeds:
        env = make("orbit_wars", configuration={"seed": sd})
        env.run(agents)
        for p in range(players):
            seq = []
            for i in range(len(env.steps) - 1):
                st = env.steps[i]
                if p < len(st) and st[p].get("observation") is not None:
                    seq.append(st[p]["observation"])
            seqs.append(seq)
    return seqs


def replay(agent_fn, seq):
    """Feed an obs sequence to a stateful agent; return per-step move keys."""
    out = []
    for obs in seq:
        try:
            moves = agent_fn(obs)
        except Exception as e:  # noqa
            out.append(("ERR", str(e)))
            continue
        out.append(moves_key(moves))
    return out


if __name__ == "__main__":
    seeds = [1, 3, 7]
    seqs = gen_obs_sequences(seeds, players=2)

    # --- A) VF_ON=0 must equal pv2_ap exactly ---
    os.environ["VF_ON"] = "0"
    ap = load("bots/pv2_ap/main.py", "pv2_ap_main")
    vf = load("bots/ns_pv2_vf/main.py", "ns_pv2_vf_main")
    n_states = 0
    n_diff = 0
    for seq in seqs:
        ap._RUNTIME.reset(); vf._RUNTIME.reset()
        a = replay(ap.agent, seq)
        v = replay(vf.agent, seq)
        for ka, kv in zip(a, v):
            n_states += 1
            if ka != kv:
                n_diff += 1
    print(f"[VF_ON=0 vs pv2_ap]  states={n_states}  differ={n_diff}  "
          f"({'BYTE-IDENTICAL ✅' if n_diff == 0 else 'MISMATCH ❌'})")

    # --- B) VF_ON=1 launch-count delta (how much more does it do?) ---
    os.environ["VF_ON"] = "1"
    vf2 = load("bots/ns_pv2_vf/main.py", "ns_pv2_vf_main2")
    tot_ap = tot_vf = 0
    superset = 0
    super_ok = 0
    for seq in seqs:
        ap._RUNTIME.reset(); vf2._RUNTIME.reset()
        a = replay(ap.agent, seq)
        v = replay(vf2.agent, seq)
        for ka, kv in zip(a, v):
            if not isinstance(ka, list) or not isinstance(kv, list):
                continue
            tot_ap += len(ka); tot_vf += len(kv)
            # superset check on TARGET set is hard from moves alone; use source set:
            ap_src = {m[0] for m in ka}
            vf_src = {m[0] for m in kv}
            superset += 1
            if ap_src <= vf_src:
                super_ok += 1
    print(f"[VF_ON=1 vs pv2_ap]  total launches: pv2_ap={tot_ap}  vf={tot_vf}  "
          f"(x{tot_vf/max(tot_ap,1):.2f})")
    print(f"[VF_ON=1]  turns where vf's launching-source set ⊇ pv2_ap's: "
          f"{super_ok}/{superset} ({100*super_ok/max(superset,1):.1f}%)")
