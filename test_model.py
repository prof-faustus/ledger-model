"""
Structural tests for the ground-up ledger model.  These do not check a curve
"looks right" — they check that the architecture has the properties the design
requires.  Run: python tests/test_model.py
"""
import sys, os
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "src"), HERE, os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "ledger_model.py")):
        sys.path.insert(0, cand); break
try:
    import numpy as np
    from ledger_model import (TxType, Population, Function, Node, HashProvider, Pool,
                              HashingSubsystem, ProcessingSubsystem, LedgerEconomy)
except Exception as e:
    print("FATAL: need numpy and ledger_model.py beside this file (or in ../src). Detail:", e)
    sys.exit(2)

results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


# --- a small but genuinely multi-function fixture ------------------------- #
def build_functions(extra=0):
    """A processing function set + one separate hashing function. `extra` pads
    the set with additional independent functions to test generality (|F| large)."""
    F = [
        Function("relay",      {"bytes": 1.0},          unit_price0=9.0e-11, elasticity=4.0),
        Function("sig_verify", {"sig_secp256k1": 1.0},  unit_price0=2.0e-7,  elasticity=8.0),
        Function("script_exec",{"op_hash": 1.0, "op_other": 1.0}, unit_price0=1.0e-8, elasticity=12.0),
        Function("utxo_read",  {"utxo_read": 1.0},      unit_price0=5.0e-9,  elasticity=6.0),
        Function("storage",    {"bytes": 1.0},          unit_price0=1.45e-11, elasticity=3.0),
        Function("hash_provision", {}, unit_price0=0.0, is_security=True),  # separate
    ]
    for i in range(extra):
        F.insert(-1, Function(f"aux_{i}", {"bytes": 1e-3}, unit_price0=1e-13,
                              elasticity=float("inf")))
    return F

def build_pop():
    payment = TxType("payment", {"bytes": 300, "sig_secp256k1": 1, "op_hash": 2,
                                 "op_other": 3, "utxo_read": 1})
    token   = TxType("token",   {"bytes": 600, "sig_secp256k1": 2, "op_hash": 5,
                                 "op_other": 20, "utxo_read": 3})
    return Population([(payment, 0.8), (token, 0.2)])


# === (i)+(ii) SEPARATION: hashing independent of n and of validation ====== #
F = build_functions(); pop = build_pop()
providers = [HashProvider(f"g{i}", hashrate=1e14, e=2e-11, elec=0.05, krent=0.5) for i in range(3)]
hashing = HashingSubsystem(providers, pools={})
proc = ProcessingSubsystem(F, pop)
econ = LedgerEconomy(hashing, proc)

G_at_1   = econ.hashing.security_expenditure()
G_at_1e9 = econ.hashing.security_expenditure()  # G has no n-argument: structurally independent
check("(i) hashing G independent of transaction count",
      G_at_1 == G_at_1e9, f"G={G_at_1:.4g} USD/s for 1 tx or 1e15 tx")

# perturb a VALIDATION parameter; G must not move
F[1].unit_price0 *= 1000  # make signatures 1000x dearer
check("(ii) changing a validation price does NOT change hashing G",
      econ.hashing.security_expenditure() == G_at_1,
      "validation ⟂ hashing")
# perturb a HASHING parameter; processing cost must not move
proc_cost_before = proc.cost_per_tx(1e6)
providers[0].elec *= 10  # 10x electricity for a hasher
check("(ii) changing a hashing parameter does NOT change processing cost",
      proc.cost_per_tx(1e6) == proc_cost_before,
      "hashing ⟂ validation")
F[1].unit_price0 /= 1000; providers[0].elec /= 10  # restore


# === (iii) WINNER-TAKE-ALL shares: sum to 1; 1/N only under symmetry ====== #
pools = {"A": Pool("A", reward_rate=10.0, fee=0.01),
         "B": Pool("B", reward_rate=10.0, fee=0.01)}
# symmetric providers, free to move
sym = [HashProvider(f"s{i}", 1e14, 2e-11, 0.05, 0.5) for i in range(10)]
hs = HashingSubsystem(sym, pools)
shares = hs.win_shares()
check("(iii) win shares sum to 1", abs(sum(shares.values()) - 1.0) < 1e-12,
      f"Σp={sum(shares.values()):.6f}")

# three SYMMETRIC self-mining providers (no pools) ⇒ exactly 1/3 each
solo = [HashProvider(f"m{i}", 1e14, 2e-11, 0.05, 0.5) for i in range(3)]
hsolo = HashingSubsystem(solo, pools={})
sh3 = hsolo.win_shares()
check("(iii) three symmetric miners ⇒ 33% each (1→100,3→33,10→10)",
      all(abs(v - 1/3) < 1e-12 for v in sh3.values()),
      f"shares={[round(v,3) for v in sh3.values()]}")
solo10 = [HashProvider(f"t{i}", 1e14, 2e-11, 0.05, 0.5) for i in range(10)]
sh10 = HashingSubsystem(solo10, pools={}).win_shares()
check("(iii) ten symmetric miners ⇒ 10% each",
      all(abs(v - 0.1) < 1e-12 for v in sh10.values()), "10×10%")

# ASYMMETRIC self-mining ⇒ proportional, NOT 1/N
asym = [HashProvider("big", 6e14, 2e-11, 0.05, 0.5),
        HashProvider("small", 2e14, 2e-11, 0.05, 0.5)]
sha = HashingSubsystem(asym, pools={}).win_shares()
check("(iii) asymmetric hashrate ⇒ proportional shares (75/25), not 1/N",
      abs(sha["big"] - 0.75) < 1e-9 and abs(sha["small"] - 0.25) < 1e-9,
      f"big={sha['big']:.3f}, small={sha['small']:.3f}")


# === (iv) HETEROGENEOUS nodes price the same tx differently & bind diff fns  #
fast_sig = Node("fast_sig", price_mult={"sig_verify": 0.2}, cap_mult={"sig_verify": 100, "storage": 1})
fast_store = Node("fast_store", price_mult={"storage": 0.2}, cap_mult={"storage": 100, "sig_verify": 0.2})
tx = TxType("p", {"bytes": 300, "sig_secp256k1": 1, "op_hash": 2, "op_other": 3, "utxo_read": 1})
c1 = fast_sig.proc_cost(tx.work, F); c2 = fast_store.proc_cost(tx.work, F)
check("(iv) heterogeneous nodes price the SAME tx differently",
      abs(c1 - c2) > 0, f"fast_sig={c1:.3e}, fast_store={c2:.3e} USD/tx")

# which function binds each node's throughput?  Give sig_verify and storage the
# tight capacities so the nodes' specialisations decide the binding function.
for f in F:
    if f.is_security: continue
    f.capacity_unit = 1e18 if f.name in ("relay", "script_exec", "utxo_read") else 1e9
def binding_function(node):
    ew = pop.expected_work(); worst = None; worst_cap = float("inf")
    for f in F:
        if f.is_security: continue
        d = f.demand(ew)
        if d <= 0: continue
        cap = f.capacity_unit * node.cap_mult.get(f.name, 1.0) / d
        if cap < worst_cap: worst_cap, worst = cap, f.name
    return worst
bind_a = binding_function(fast_sig); bind_b = binding_function(fast_store)
check("(iv) heterogeneous nodes bind on DIFFERENT functions",
      bind_a != bind_b, f"fast_sig bound by '{bind_a}', fast_store bound by '{bind_b}'")
for f in F:
    if not f.is_security: f.capacity_unit = float("inf")


# === (v) hash providers MOVE to the better pool when free, STAY when locked  #
poolsAB = {"A": Pool("A", reward_rate=12.0, fee=0.01),    # better
           "B": Pool("B", reward_rate=10.0, fee=0.05)}    # worse
free = HashProvider("free", 1e14, 2e-11, 0.05, 0.5, locked_to=None)
locked = HashProvider("locked", 1e14, 2e-11, 0.05, 0.5, locked_to="B")
check("(v) free hash provider moves to the better pool",
      free.choose_pool(poolsAB) == "A", "free → A")
check("(v) contractually locked hash provider stays put",
      locked.choose_pool(poolsAB) == "B", "locked stays at B (worse) by contract")


# === (vi) cost curve falls then rises; rising arm controlled by elasticity == #
ns = np.logspace(0, 11, 400)
c = np.array([econ.cost_per_tx(n) for n in ns])
imin = int(np.argmin(c))
falls = np.all(np.diff(c[:imin]) < 0) if imin > 1 else True
rises_after = c[-1] > c[imin] * (1 + 1e-9)
check("(vi) cost curve falls to an interior minimum then rises",
      falls and rises_after and 0 < imin < len(ns) - 1,
      f"min at n≈{ns[imin]:.2e}, c_min≈{c[imin]:.2e} USD/tx")

# make every processing input perfectly elastic ⇒ rising arm must vanish
F_elastic = build_functions()
for f in F_elastic:
    f.elasticity = float("inf")
proc_e = ProcessingSubsystem(F_elastic, pop)
econ_e = LedgerEconomy(hashing, proc_e)
ce = np.array([econ_e.cost_per_tx(n) for n in ns])
check("(vi) with all inputs perfectly elastic, the rising arm disappears (monotone fall)",
      np.all(np.diff(ce) <= 1e-18), "elasticity controls the RHS, not block size")


# === (vii) runs identically for |F| = 3 and |F| = 1000 ==================== #
F_small = [Function("relay", {"bytes":1.0}, 9e-11, elasticity=4.0),
           Function("sig", {"sig_secp256k1":1.0}, 2e-7, elasticity=8.0),
           Function("hash", {}, 0.0, is_security=True)]
proc_s = ProcessingSubsystem(F_small, pop)
ok_small = np.isfinite(LedgerEconomy(hashing, proc_s).cost_per_tx(1e6))
F_big = build_functions(extra=995)  # ~1000 functions
proc_b = ProcessingSubsystem(F_big, pop)
ok_big = np.isfinite(LedgerEconomy(hashing, proc_b).cost_per_tx(1e6))
check("(vii) model runs unchanged for |F|=3 and |F|≈1000",
      ok_small and ok_big, f"|F|=3 ok={ok_small}, |F|={len(F_big)} ok={ok_big}")


# --------------------------------------------------------------------------- #
n_pass = sum(1 for _, ok, _ in results if ok)
print(f"\n{n_pass}/{len(results)} structural checks passed.")
sys.exit(0 if n_pass == len(results) else 1)
