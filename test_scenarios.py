"""
test_scenarios.py — checkpointed, fail-fast, observable every-scenario test.

Design contract (so a run NEVER wastes time):
  * HEARTBEAT: a status line is printed at least every HEARTBEAT_SECS seconds and
    every CHECKPOINT_EVERY scenarios — there is never a silent stretch.
  * FAIL-FAST: the instant any structural invariant breaks, or any scenario
    raises, the run STOPS and prints the exact reproducing seed plus the failing
    invariant and the scenario shape. Nothing is allowed to escalate.
  * REPRODUCIBLE: scenario k uses seed BASE_SEED+k, so a reported failure is
    reproduced exactly with:  python tests/test_scenarios.py --only k
  * COPY-PASTEABLE: every checkpoint line is plain text to paste straight back.

Usage:
  python tests/test_scenarios.py              # default N scenarios
  python tests/test_scenarios.py 100000       # run 100000 scenarios
  python tests/test_scenarios.py --only 4173  # rerun ONE scenario (a reported seed)
"""
import sys, os, time, traceback

# ---- robust import: works whether files are flat or in src/ + tests/ -------
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "src"), HERE, os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "ledger_model.py")):
        sys.path.insert(0, cand); break
try:
    import numpy as np
except Exception as e:
    print("FATAL: numpy is required (pip install numpy). Detail:", e); sys.exit(2)
try:
    from ledger_model import (TxType, Population, Function, Node, HashProvider,
                              Pool, HashingSubsystem, ProcessingSubsystem, LedgerEconomy)
except Exception as e:
    print("FATAL: cannot import ledger_model.py — keep it next to this file or in ../src.")
    print("Detail:", e); sys.exit(2)

# ---------------------------------------------------------------------------- #
BASE_SEED        = 20260621
CHECKPOINT_EVERY = 200      # scenarios between status lines
HEARTBEAT_SECS   = 30       # max seconds of silence allowed
COORDS = ["bytes", "sig_secp256k1", "sig_schnorr", "op_hash", "op_other",
          "utxo_read", "utxo_write", "data_bytes"]

# parse args
N_SCENARIOS = 5000
ONLY = None
args = sys.argv[1:]
if args and args[0] == "--only":
    ONLY = int(args[1]); N_SCENARIOS = 1
elif args:
    N_SCENARIOS = int(args[0])


# ---- scenario builders (seeded per scenario ⇒ exact reproducibility) -------
def rand_functions(rng):
    k = int(rng.integers(3, 1001)) if rng.random() < 0.04 else int(rng.integers(3, 40))
    F = []
    for i in range(k):
        nc = int(rng.integers(1, 4))
        coeffs = {c: float(rng.uniform(0.1, 2.0))
                  for c in rng.choice(COORDS, size=nc, replace=False)}
        F.append(Function(f"f{i}", coeffs, float(10 ** rng.uniform(-12, -6)),
                          float(10 ** rng.uniform(6, 12)),
                          (float("inf") if rng.random() < 0.4 else float(rng.uniform(1.5, 20)))))
    F.append(Function("hash_provision", {}, 0.0, is_security=True))
    return F

def rand_population(rng):
    m = int(rng.integers(1, 6)); members = []
    for j in range(m):
        nc = int(rng.integers(1, len(COORDS) + 1))
        work = {c: float(rng.uniform(1, 1000))
                for c in rng.choice(COORDS, size=nc, replace=False)}
        members.append((TxType(f"t{j}", work), float(rng.uniform(0.1, 1.0))))
    return Population(members)

def rand_providers(rng):
    g = int(rng.integers(1, 51)); pools = {}
    if rng.random() < 0.7:
        for p in range(int(rng.integers(1, 6))):
            pools[f"P{p}"] = Pool(f"P{p}", float(rng.uniform(1, 50)), float(rng.uniform(0, 0.2)))
    provs = []
    for i in range(g):
        lock = (str(rng.choice(list(pools))) if (pools and rng.random() < 0.3) else None)
        provs.append(HashProvider(f"g{i}", float(10 ** rng.uniform(10, 16)),
                                  float(rng.uniform(1e-12, 1e-10)), float(rng.uniform(0.01, 0.3)),
                                  float(rng.uniform(0, 5)), lock))
    return provs, pools

def rand_node(rng, F, name):
    pm = {f.name: float(10 ** rng.uniform(-1, 1)) for f in F if not f.is_security and rng.random() < 0.5}
    cm = {f.name: float(10 ** rng.uniform(-1, 2)) for f in F if not f.is_security and rng.random() < 0.5}
    return Node(name, pm, cm)


def run_one(idx):
    """Run scenario idx. Return (ok, failed_invariants, shape, het_priced, het_bind, interior)."""
    rng = np.random.default_rng(BASE_SEED + idx)
    failed = []
    def inv(name, cond):
        if not bool(cond):
            failed.append(name)

    F = rand_functions(rng); pop = rand_population(rng)
    provs, pools = rand_providers(rng)
    hashing = HashingSubsystem(provs, pools)
    proc = ProcessingSubsystem(F, pop, baseline_n=float(10 ** rng.uniform(0, 3)))
    econ = LedgerEconomy(hashing, proc)
    shape = f"|F|={len(F)} providers={len(provs)} pools={len(pools)}"

    # (1) winner-take-all shares: sum to 1 AND exactly hashrate-proportional
    H = hashing.allocate(); tot = sum(H.values())
    sh = hashing.win_shares()
    inv("shares sum to 1", abs(sum(sh.values()) - 1.0) < 1e-9)
    inv("shares exactly hashrate-proportional (no 1/N)",
        all(abs(sh[k] - H[k] / tot) < 1e-9 for k in H))

    # (2) SEPARATION both ways (exact restores ⇒ no float drift)
    G0 = hashing.security_expenditure()
    fidx = int(rng.integers(0, len(F)))
    if not F[fidx].is_security:
        o = F[fidx].unit_price0; F[fidx].unit_price0 = o * 7.0
        inv("validation price never moves G", hashing.security_expenditure() == G0)
        F[fidx].unit_price0 = o
    p0 = proc.cost_per_tx(1e6)
    gidx = int(rng.integers(0, len(provs)))
    oe = provs[gidx].elec; provs[gidx].elec = oe * 3.0
    inv("hashing param never moves processing cost", proc.cost_per_tx(1e6) == p0)
    provs[gidx].elec = oe

    # (3) mobility: free→max-net pool; locked stays
    if pools:
        for gp in provs:
            ch = gp.choose_pool(pools)
            if gp.locked_to is not None:
                inv("locked provider stays", ch == gp.locked_to)
            else:
                best = max(pools, key=lambda nm: pools[nm].reward_rate * (1 - pools[nm].fee))
                inv("free provider takes max-net pool",
                    abs(pools[ch].reward_rate*(1-pools[ch].fee)
                        - pools[best].reward_rate*(1-pools[best].fee)) < 1e-9)

    # (4) heterogeneity counters
    A = rand_node(rng, F, "A"); B = rand_node(rng, F, "B")
    txt = pop.members[0][0]
    het_priced = 1 if A.proc_cost(txt.work, F) != B.proc_cost(txt.work, F) else 0
    def binder(node):
        ew = pop.expected_work(); w, wc = None, float("inf")
        for f in F:
            if f.is_security: continue
            d = f.demand(ew)
            if d <= 0: continue
            c = f.capacity_unit * node.cap_mult.get(f.name, 1.0) / d
            if c < wc: wc, w = c, f.name
        return w
    het_bind = 1 if binder(A) != binder(B) else 0

    # (5) curve unimodal (trough, never a peak); all-elastic ⇒ monotone fall
    ns = np.logspace(0, 12, 40)
    c = np.array([econ.cost_per_tx(n) for n in ns])
    inv("curve finite", bool(np.all(np.isfinite(c))))
    s = np.sign(np.diff(c)); s = s[s != 0]
    changes = int(np.sum(np.diff(s) != 0)) if len(s) > 1 else 0
    peak = (len(s) > 1 and np.any((s[:-1] > 0) & (s[1:] < 0)))
    inv("curve unimodal (falls then rises, never a peak)",
        changes <= 1 and not (changes == 1 and peak))
    interior = 1 if (any(np.isfinite(f.elasticity) for f in F if not f.is_security)
                     and G0 > 0 and 0 < int(np.argmin(c)) < len(ns) - 1) else 0
    Fe = [Function(f.name, dict(f.demand_coeffs), f.unit_price0, f.capacity_unit,
                   float("inf"), f.is_security) for f in F]
    ce = np.array([LedgerEconomy(hashing, ProcessingSubsystem(Fe, pop)).cost_per_tx(n) for n in ns])
    inv("all-elastic ⇒ monotone falling", bool(np.all(np.diff(ce) <= 1e-15)))

    inv("runs for this |F|", np.isfinite(econ.cost_per_tx(1e6)))
    return (len(failed) == 0, failed, shape, het_priced, het_bind, interior)


# ============================== driver ===================================== #
def halt(idx, reason, shape="", failed=None, tb=""):
    print("\n" + "=" * 64)
    print(f"HALTED at scenario {idx}  —  {reason}")
    print(f"  reproduce this exact scenario with:  python {os.path.basename(sys.argv[0])} --only {idx}")
    print(f"  (seed = BASE_SEED + idx = {BASE_SEED + idx})")
    if shape:   print(f"  scenario shape: {shape}")
    if failed:  print(f"  failed invariants: {failed}")
    if tb:      print("  traceback:\n" + tb)
    print("=" * 64)
    sys.exit(1)

if ONLY is not None:
    print(f"[single-scenario rerun] idx={ONLY} seed={BASE_SEED+ONLY}")
    try:
        ok, failed, shape, *_ = run_one(ONLY)
    except Exception:
        halt(ONLY, "scenario raised", tb=traceback.format_exc())
    if not ok:
        halt(ONLY, "invariant(s) failed", shape, failed)
    print(f"[single-scenario rerun] idx={ONLY} PASSED — {shape}")
    sys.exit(0)

t0 = time.time(); last = t0
het_priced = het_bind = interior = 0
print(f"[start] {N_SCENARIOS} scenarios, base_seed={BASE_SEED}, "
      f"checkpoint every {CHECKPOINT_EVERY} or {HEARTBEAT_SECS}s. Fail-fast ON.")
for k in range(N_SCENARIOS):
    try:
        ok, failed, shape, hp, hb, it = run_one(k)
    except Exception:
        halt(k, "scenario raised an exception", tb=traceback.format_exc())
    if not ok:
        halt(k, "structural invariant(s) failed", shape, failed)
    het_priced += hp; het_bind += hb; interior += it
    now = time.time()
    if (k + 1) % CHECKPOINT_EVERY == 0 or (now - last) >= HEARTBEAT_SECS or k == N_SCENARIOS - 1:
        el = now - t0; rate = (k + 1) / el if el > 0 else 0.0
        print(f"[ckpt] {k+1}/{N_SCENARIOS} ok | elapsed {el:6.1f}s | {rate:6.1f}/s "
              f"| het_priced {het_priced} | het_bind {het_bind} | interior_min {interior} "
              f"| failures 0")
        last = now
el = time.time() - t0
print(f"\n[DONE] {N_SCENARIOS}/{N_SCENARIOS} scenarios passed every invariant in {el:.1f}s.")
print(f"       heterogeneity: priced-differently {het_priced}, bound-differently {het_bind}, "
      f"interior-sweet-spot {interior}.")
sys.exit(0)
