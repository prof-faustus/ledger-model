LEDGER ECONOMY MODEL — ground-up, processing-based, two separate subsystems.
All four files live in ONE folder. No subfolders, no path setup.

REQUIREMENT: Python 3.9+ and numpy.   pip install numpy

RUN (from inside this folder):
    python test_model.py && python test_scenarios.py

  test_model.py      — 14 structural checks (fast). Prints PASS/FAIL per check.
  test_scenarios.py  — randomized every-scenario test. Checkpointed + fail-fast.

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
