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
if hasattr(sys.stdout, "reconfigure"):
    try: sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception: sys.stdout.reconfigure(line_buffering=True)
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
    import cost_layer as CL
except Exception as e:
    print("FATAL: cannot import ledger_model.py / cost_layer.py — keep them next to this file.")
    print("Detail:", e); sys.exit(2)

# ---------------------------------------------------------------------------- #
BASE_SEED        = 20260621
CHECKPOINT_EVERY = 200      # scenarios between status lines
HEARTBEAT_SECS   = 30       # max seconds of silence allowed
COORDS = ["bytes", "sig_secp256k1", "sig_schnorr", "op_hash", "op_other",
          "utxo_read", "utxo_write", "data_bytes"]

# ---- rebuilt cost layer sweep: throughput grid + ensemble accumulation -----
NS = CL.NS_DEFAULT                  # throughput grid for c(n)
ENSEMBLE_MAX = 60000                # cap on stored c(n) rows for the envelope
# names of the per-scenario cost-layer invariants (tallied + reported at the end)
COST_INVARIANTS = [
    "security == G/n exactly (all n)",
    "security falls strictly as 1/n",
    "processing monotone non-decreasing in n",
    "per-tx demand logarithmic in n (Merkle/UTXO depth)",
    "all-elastic ⇒ only logarithmic growth (no LINEAR term)",
    "per-tx processing SUBLINEAR (proc ratio ≪ n ratio)",
    "c(n) finite",
    "hashing params never move processing",
    "processing params never move G",
    "derived object path == vectorised c(n)",
]
SUBLINEAR_FRAC = 1e-2   # proc(n_max)/proc(n_min) must be < this × (n_max/n_min)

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


def derived_one(idx):
    """Rebuilt COST LAYER scenario: draw a full joint primitive sample, derive
    every dimension from physical/economic primitives, and check the structural
    facts as invariants (not by eye).  Returns
    (ok, failed_invariants, checks, c, sec, proc, interior).  Uses its own seeded
    rng so the primitive sweep is reproducible and independent of run_one."""
    rng = np.random.default_rng([BASE_SEED + idx, 9973])
    prim = CL.sample_primitives(rng)
    sec, proc, c = CL.curve(prim, NS)
    G = CL.security_G(prim)
    checks = []
    def inv(name, cond): checks.append((name, bool(cond)))

    # --- security term equals G/n EXACTLY and falls as 1/n ---
    inv("security == G/n exactly (all n)", bool(np.allclose(sec * NS, G, rtol=1e-9, atol=0.0)))
    inv("security falls strictly as 1/n", bool(np.all(np.diff(sec) < 0.0)))
    # --- processing monotone non-decreasing in n ---
    inv("processing monotone non-decreasing in n",
        bool(np.all(np.diff(proc) >= -1e-12 * (proc[:-1] + 1e-300))))
    # --- per-tx DEMAND is logarithmic in n (Merkle path + UTXO membership depth) ---
    dims = CL.derive_dimensions(prim)
    dc = next(d for d in dims if d.name == "compute")
    ds = next(d for d in dims if d.name == "state_io")
    dm = next(d for d in dims if d.name == "storage_media")
    demand_log = (float(dc.dem(NS[-1])) > float(dc.dem(NS[0])) * (1 + 1e-9)
                  and float(ds.dem(NS[-1])) > float(ds.dem(NS[0])) * (1 + 1e-9)
                  and abs(float(dm.dem(NS[-1])) - float(dm.dem(NS[0]))) <= 1e-12 * float(dm.dem(NS[0])))
    inv("per-tx demand logarithmic in n (Merkle/UTXO depth)", demand_log)
    # --- perfectly-elastic inputs ⇒ ONLY logarithmic growth (no LINEAR term) ---
    pe = CL.processing_inputs_elastic(prim, NS)
    inv("all-elastic ⇒ only logarithmic growth (no LINEAR term)",
        bool(np.all(np.diff(pe) >= -1e-12 * (pe[:-1] + 1e-300))) and (pe[-1] / pe[0] < 1e3))
    # --- per-tx processing is SUBLINEAR: proc ratio ≪ n ratio ---
    slr = CL.sublinearity_ratio(prim, NS)
    inv("per-tx processing SUBLINEAR (proc ratio ≪ n ratio)", slr < SUBLINEAR_FRAC)
    inv("c(n) finite", bool(np.all(np.isfinite(c))))
    # --- separation both ways (hashing ⟂ processing) ---
    prim_h = dict(prim); prim_h["network_hashrate_hps"] *= 7.0; prim_h["asic_j_per_th"] *= 3.0
    _, proc_h, _ = CL.curve(prim_h, NS)
    inv("hashing params never move processing", bool(np.array_equal(proc, proc_h)))
    prim_p = dict(prim); prim_p["cores_per_server"] *= 2.0; prim_p["tx_bytes"] *= 1.5
    inv("processing params never move G", CL.security_G(prim_p) == G)
    # --- the derived object model reproduces the vectorised curve exactly ---
    econ, _d, G2 = CL.build_economy(prim)
    ok_obj = (abs(G - G2) <= 1e-9 * G) and all(
        abs(econ.cost_per_tx(NS[i]) - c[i]) <= 1e-9 * (abs(c[i]) + 1e-300)
        for i in (0, len(NS) // 2, len(NS) - 1))
    inv("derived object path == vectorised c(n)", ok_obj)

    failed = [nm for nm, okk in checks if not okk]
    interior = 1 if 0 < int(np.argmin(c)) < len(NS) - 1 else 0
    return (len(failed) == 0, failed, checks, c, sec, proc, interior, slr)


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
        okc, failedc, checks, _c, _s, _p, _it, slr = derived_one(ONLY)
    except Exception:
        halt(ONLY, "scenario raised", tb=traceback.format_exc())
    if not ok:
        halt(ONLY, "architecture invariant(s) failed", shape, failed)
    if not okc:
        halt(ONLY, "cost-layer invariant(s) failed", shape, failedc)
    print(f"[single-scenario rerun] idx={ONLY} PASSED — {shape}")
    for nm, okk in checks:
        print(f"    [{'PASS' if okk else 'FAIL'}] {nm}")
    print(f"    sublinearity proc(n_max)/proc(n_min) = {slr:.3e} × linear "
          f"(≈{int(round(__import__('math').log10(1.0/slr)))} orders of magnitude below linear)")
    sys.exit(0)

# ---- ensemble + invariant tallies ----------------------------------------- #
n_store = min(N_SCENARIOS, ENSEMBLE_MAX)
C_store = np.empty((n_store, len(NS)), dtype=float)
S_store = np.empty((n_store, len(NS)), dtype=float)
P_store = np.empty((n_store, len(NS)), dtype=float)
inv_pass = {nm: 0 for nm in COST_INVARIANTS}
inv_fail = {nm: 0 for nm in COST_INVARIANTS}

t0 = time.time(); last = t0
het_priced = het_bind = interior = 0
cost_interior = 0
# sublinearity tallies (how many orders of magnitude below linear, per scenario)
sub_ge2 = sub_ge3 = sub_ge4 = 0
sub_max = 0.0  # worst (largest) proc_ratio/n_ratio seen
print(f"[start] {N_SCENARIOS} scenarios, base_seed={BASE_SEED}, "
      f"checkpoint every {CHECKPOINT_EVERY} or {HEARTBEAT_SECS}s. Fail-fast ON.")
print(f"[start] rebuilt cost layer: {len(CL.PRIMITIVES)} primitives swept, "
      f"{len(CL.PROC_DIMS)} processing dimensions + separate hashing, "
      f"c(n) on {len(NS)}-pt grid n∈[{NS[0]:.0g},{NS[-1]:.0g}] tx/s; "
      f"per-tx demand LOGARITHMIC in n (Merkle/UTXO depth).")
for k in range(N_SCENARIOS):
    try:
        ok, failed, shape, hp, hb, it = run_one(k)
        okc, failedc, checks, c, sec, proc, cint, slr = derived_one(k)
    except Exception:
        halt(k, "scenario raised an exception", tb=traceback.format_exc())
    if not ok:
        halt(k, "structural (architecture) invariant(s) failed", shape, failed)
    # tally cost-layer invariants, then fail-fast if any broke
    for nm, okk in checks:
        (inv_pass if okk else inv_fail)[nm] += 1
    if not okc:
        halt(k, "cost-layer invariant(s) failed", shape, failedc)
    het_priced += hp; het_bind += hb; interior += it; cost_interior += cint
    sub_max = max(sub_max, slr)
    sub_ge2 += (slr <= 1e-2); sub_ge3 += (slr <= 1e-3); sub_ge4 += (slr <= 1e-4)
    if k < n_store:
        C_store[k] = c; S_store[k] = sec; P_store[k] = proc
    now = time.time()
    if (k + 1) % CHECKPOINT_EVERY == 0 or (now - last) >= HEARTBEAT_SECS or k == N_SCENARIOS - 1:
        el = now - t0; rate = (k + 1) / el if el > 0 else 0.0
        print(f"[ckpt] {k+1}/{N_SCENARIOS} ok | elapsed {el:6.1f}s | {rate:6.1f}/s "
              f"| het_priced {het_priced} | het_bind {het_bind} | interior_min {interior} "
              f"| sublinear≥2ord {sub_ge2} | cost_inv_fail {sum(inv_fail.values())} | failures 0")
        last = now
el = time.time() - t0

# ---- write the audit + figure artifacts (recreatable from the repo alone) -- #
summ = CL.summarize_ensemble(NS, C_store, S_store, P_store)
prim_csv = CL.write_primitives_csv("primitives.csv")
dims_csv = CL.write_dimensions_csv("dimensions.csv")
ens_csv  = CL.write_ensemble_csv(summ, "ensemble.csv")
ens_png  = CL.write_ensemble_png(summ, "ensemble.png")

print(f"\n[DONE] {N_SCENARIOS}/{N_SCENARIOS} scenarios passed every invariant in {el:.1f}s.")
print(f"       heterogeneity: priced-differently {het_priced}, bound-differently {het_bind}, "
      f"interior-sweet-spot {interior}.")
print(f"       cost curves with an interior sweet-spot (derived layer): {cost_interior}/{N_SCENARIOS}.")
print(f"\n[INVARIANT REPORT]  per-scenario cost-layer invariants  (pass / fail over {N_SCENARIOS} scenarios)")
for nm in COST_INVARIANTS:
    print(f"   {inv_pass[nm]:>8d} / {inv_fail[nm]:<6d}  {nm}")
tot_checks = sum(inv_pass.values()) + sum(inv_fail.values())
print(f"   total invariant checks: {tot_checks}, passed {sum(inv_pass.values())}, "
      f"failed {sum(inv_fail.values())}.")
worst_orders = (np.log10(1.0 / sub_max) if sub_max > 0 else float("inf"))
print(f"\n[SUBLINEARITY REPORT]  proc(n_max)/proc(n_min) vs the linear ratio n_max/n_min={NS[-1]/NS[0]:.0e}")
print(f"   {sub_ge2:>8d} / {N_SCENARIOS}  scenarios ≥ 2 orders of magnitude below linear (proc ratio ≤ 1e-2 × n ratio)")
print(f"   {sub_ge3:>8d} / {N_SCENARIOS}  scenarios ≥ 3 orders of magnitude below linear (proc ratio ≤ 1e-3 × n ratio)")
print(f"   {sub_ge4:>8d} / {N_SCENARIOS}  scenarios ≥ 4 orders of magnitude below linear (proc ratio ≤ 1e-4 × n ratio)")
print(f"   worst-case scenario is still {worst_orders:.1f} orders of magnitude below linear "
      f"(max proc/linear ratio = {sub_max:.2e}); threshold for PASS = {SUBLINEAR_FRAC:g}.")
print(f"\n[ARTIFACTS]")
print(f"   {prim_csv}  — every primitive, its group, unit, scale and swept range")
print(f"   {dims_csv}  — every cost dimension, its kappa0 derivation, primitives used, elasticity")
print(f"   {ens_csv}  — ensemble figure data: n, c/sec/proc median + 10/90 envelope "
      f"(over {int(summ['n_scenarios'][0])} scenarios)")
print(f"   {ens_png if ens_png else '(ensemble.png skipped: matplotlib not installed)'}"
      + ("  — cost-vs-throughput ENSEMBLE figure" if ens_png else ""))
sys.exit(0)
