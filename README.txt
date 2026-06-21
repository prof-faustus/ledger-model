LEDGER ECONOMY MODEL — ground-up, processing-based, two separate subsystems.
All files live in ONE folder. No subfolders, no path setup.

REQUIREMENT: Python 3.9+ and numpy (matplotlib optional, for the PNG figure).
    pip install numpy matplotlib

FILES:
  ledger_model.py    — the architecture (functions, nodes, hashing/processing).
  cost_layer.py      — the COST layer, REBUILT from physical/economic primitives.
                       Every $/byte, $/op, $/access, $/hash is DERIVED from named
                       primitives (areal density, $/drive, W/TB, $/Gbps, ops/s,
                       J/TH, $/kWh, ...), each a free variable with a wide range.
                       No unit price is hand-picked; the figure is an ENSEMBLE.
  test_model.py      — 21 structural checks (fast). Prints PASS/FAIL per check.
  test_scenarios.py  — randomized every-scenario test + full primitive sweep.
                       Checkpointed + fail-fast; writes the CSV/PNG artifacts.

RUN (from inside this folder):
    python test_model.py && python test_scenarios.py

ARTIFACTS written by test_scenarios.py (every number recreatable from the repo):
  primitives.csv  — every primitive, its group/unit/scale and swept [lo,hi] range.
  dimensions.csv  — every cost dimension, its kappa0 derivation + primitives used.
  ensemble.csv    — cost-vs-throughput figure DATA: n, c/security/processing
                    median + 10/90 envelope across the whole sweep.
  ensemble.png    — the ensemble figure (median + 10/90 envelope; never one curve).

SCALE IT UP (your hardware):
    python test_scenarios.py 100000      # run 100000 random scenarios
    python test_scenarios.py 5000000     # five million

WHAT GOOD OUTPUT LOOKS LIKE (paste these lines back):
    [start] ...
    [ckpt] 200/5000 ok | elapsed   1.6s | 127.2/s | het_priced 196 | ... | failures 0
    ...
    [DONE] 5000/5000 scenarios passed every invariant in ...s.
  A [ckpt] line appears at least every 30 seconds — if it ever stalls, something
  is wrong; paste me the last line you saw.

IF IT HALTS (a real defect): it stops immediately and prints, e.g.
    HALTED at scenario 4173 — structural invariant(s) failed
      reproduce: python test_scenarios.py --only 4173
      failed invariants: [...]
  Paste that whole block back to me. To reproduce one scenario here:
    python test_scenarios.py --only 4173
