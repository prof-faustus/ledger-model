# The Ledger Economy — a ground-up model

Built from first principles. No existing model is reused. The literature
(orphan-race / block-size models, fee-market models, Wright's own prior work)
enters only later as objects to be **refuted**, never as a source of structure.
Every quantity below is **derived** from a primitive or is a **free parameter**;
nothing is asserted by convention, and every relationship is to be tested.

The two errors this design exists to avoid:

1. **The block-size / orphan-race error.** Treating throughput cost as if it were
   produced by block propagation and orphaning. It is not. Propagation/orphaning
   is one small effect among many; it does not govern the cost of processing
   transactions.
2. **The monolithic-miner error.** Treating a "miner" as one agent running one
   function. A miner is a **firm** that coordinates a large, open set of
   **separable functions**, and several of those functions are supplied by
   **distinct agents** (most importantly the hash providers, whom pools have
   already outsourced).

---

## Layer 0 — Primitives

### 0.1 A transaction is a vector of work content, not a scalar

A transaction `j` imposes a set of distinct physical demands on whoever
processes it. We represent it by its **work-content vector**

    a_j = ( bytes, n_sig[curve/type], n_ops[by opcode class], n_in, n_out,
            utxo_reads, utxo_writes, data_bytes, locktime_checks, ... ) ∈ ℝ^K_+

`K` is large and open-ended: each physically distinct operation a validator must
perform is its own coordinate. A simple value transfer, a multi-signature spend,
a token mint, and a data write are **different points** in ℝ^K_+. Transactions
are therefore heterogeneous, and the population is a **distribution** `μ` over
ℝ^K_+, not a single representative transaction.

Nothing here is assumed about *which* coordinates matter; the model carries all
of them and lets the data decide. Adding a coordinate never breaks the model.

### 0.2 A node is a firm composed of a large, open set of separable functions

Running a ledger is **not one task**. It is an open set `F` of separable
functions (microservices), with `|F|` in the hundreds and plausibly the
thousands. A non-exhaustive enumeration (the set is deliberately open — the model
must accept arbitrarily many):

- transport: receive, relay, deserialize, compress, peer management, DoS/rate
  limiting;
- admission: syntactic validation, policy checks, mempool admission, fee
  estimation, double-spend detection;
- execution: script execution (per opcode class), signature verification (per
  curve and per signature type), locktime/sequence checks;
- state: UTXO read, UTXO write, UTXO commitment, state snapshot, pruning,
  archival;
- assembly: transaction ordering, template construction, Merkle construction,
  header construction;
- consensus-adjacent: block validation, chain-tip management, reorg handling;
- propagation: block announce, block transfer, compact-block reconstruction;
- indexing: by txid, by address, by script, by height;
- **hash provision** — one function among many, and the one already outsourced.

Each function `f ∈ F` is specified by a tuple

    f = ( δ_f , T_f , κ_f , Q_f , s_f )

- **δ_f : ℝ^K_+ → ℝ_+** — the *demand map*: how much of function-`f`'s resource a
  transaction with work content `a` consumes. (E.g. signature verification:
  `δ_f(a) = n_sig`; storage write: `δ_f(a) = bytes`; UTXO read:
  `δ_f(a) = utxo_reads`.) Linear maps are the base case; nonlinear maps (e.g.
  state access whose unit cost grows with state size) are admitted.
- **T_f** — the *technology*: units of `f`-resource produced per second per unit
  of capital deployed to `f` (a rate), plus its energy/resource intensity.
- **κ_f** — the *unit price* of `f`-resource (USD per unit), determined by either
  the in-house technology cost or an external specialist's quote (make-or-buy),
  and **rising with aggregate demand** through a supply elasticity (Layer 2).
- **Q_f** — the *capacity*: maximum `f`-resource per second per unit deployed.
- **s_f ∈ {in-house, bought}** — the *sourcing* (make-or-buy) decision.

The key structural fact: **functions are separable**. Each can be insourced,
outsourced, specialised, scaled, or priced independently. This is what makes a
node a *configuration*, and what makes "every possible config" the natural state
space.

---

## Layer 1 — Agents

### 1.1 Nodes / pools (multi-function firms)

A node `i` is a firm that performs or procures a configuration of `F`. For each
`f` it chooses sourcing `s_f^i`, technology `T_f^i`, and capacity `Q_f^i`. Its
**per-transaction processing cost** for a transaction of type `a` is the inner
product over the processing functions:

    c_proc^i(a) = Σ_{f ∈ F_proc}  κ_f^i · δ_f(a)  =  ⟨ κ^i , δ(a) ⟩          (1)

Heterogeneity is *built in*: nodes differ in `κ^i` (different technology, energy
prices, and make-or-buy choices) and in `Q^i` (different capacities). Hence two
nodes price the *same* transaction differently, and they bind on *different*
functions. There is no representative node.

A node's **throughput capacity** is set by its *binding* function:

    n_max^i = min_{f ∈ F_proc}  Q_f^i / E_μ[ δ_f(a) ]                        (2)

so a node specialised to be fast at signatures but slow at state access is
bandwidth- or state-bound, and vice versa. Specialisation is a first-class
outcome, not an assumption.

### 1.2 Hash providers (separate, mobile suppliers)

Hash provision is a function, but it is supplied by **distinct agents**. A hash
provider `g` has hashrate capacity `H_g`, energy intensity `e_g` (J per hash),
electricity price `π_g`, and hash-capital rental `k_g`. Its cost rate is

    G_g(h_g) = h_g · e_g · π_g + k_g                                        (3)

— a function of how hard it runs, **variable**, set entirely inside the hashing
subsystem, and **independent of how many transactions exist**.

A hash provider directs its hashrate to a pool `π` under a **contract** `θ_{gπ}`.
It is **mobile**: absent a binding contract it reallocates to whichever pool
maximises its net payoff,

    max_π  [ reward share offered by π ] − [ fee charged by π ] − G_g(h_g)   (4)

subject to `θ_{gπ}` (which may lock it in for a term, or leave it free). The
contract space is part of the model: lock-in vs. free movement is an outcome of
contract economics, not a fixed assumption. Mobile hashrate makes the
hash-supply side a **contestable input market**: the credible threat of exit
disciplines pool fees (Baumol logic, *derived here*, not imported).

### 1.3 Users

Users generate the transaction stream (the distribution `μ` and the rate `n`
transactions/second) and pay fees. Demand for throughput is `n`.

---

## Layer 2 — The two separate subsystems

The central architectural claim: **hashing and validation are two separate
subsystems.** They are coupled only through the firm's budget and the fee/reward
accounting — *not* through block size, propagation, or orphaning.

### 2.1 Hashing / security subsystem (separate, variable, tx-count-independent)

Total directed hashrate `H = Σ_g h_g`. Security expenditure

    G = Σ_g G_g(h_g)                                                        (5)

is **variable** (it moves with hashrate, energy, price, hardware, competition)
and **independent of transaction count** — a block carrying 1 transaction and a
block carrying 10^15 transactions require the **same** hashing. Winner-take-all:
pool `π` wins a block with probability equal to its directed-hashrate share,

    p_π = H_π / H ,   H_π = Σ_{g: g→π} h_g                                   (6)

so one symmetric pool wins 100%, three symmetric pools 33% each, ten 10% each —
and asymmetric hashrate gives asymmetric shares. The block winner is determined
**entirely inside this subsystem**; it has nothing to do with who validated what.

### 2.2 Validation / processing subsystem (separate, scales with txs)

Processing cost is governed by the functions of §0.2 and equation (1). Aggregate
demand for function `f` at network throughput `n` is

    D_f(n) = n · E_μ[ δ_f(a) ]                                              (7)

and unit prices rise with aggregate demand through a **constant-elasticity
supply curve** for the underlying commodity (compute, storage, bandwidth,
specialist service). Deriving from supply `Q = A · P^{ε}` ⇒ `P = (Q/A)^{1/ε}`:

    κ_f(n) = κ_f^0 · ( D_f(n) / D_f^0 )^{1/ε_f}                             (8)

with `ε_f` the supply elasticity of function-`f`'s input. Inelastic inputs
(small `ε_f`) make `κ_f` rise steeply as the network scales; elastic inputs stay
flat. This is the **only** mechanism that lifts per-transaction cost at high
throughput — commodity prices forced up — and it is a separate, testable,
elasticity-parameterised statement, never a hand-picked curve.

---

## Layer 3 — Per-transaction cost and the curve

The cost to confirm a transaction is the sum of a security term and a processing
term, which live in the two **separate** subsystems:

    c(n) = G / n  +  ⟨ κ(n) , δ̄ ⟩ ,    δ̄ = E_μ[ δ(a) ]                     (9)

- **Security per transaction `G/n`.** The hashing expenditure `G` is a separate,
  tx-count-independent quantity; spreading it over the `n` transactions that
  share each block makes the per-transaction security cost fall as `1/n`. This is
  the entire role of proof-of-work in the per-transaction cost. It is **not**
  produced by orphaning and does **not** depend on block size.
- **Processing per transaction `⟨κ(n), δ̄⟩`.** The sum over the many validation,
  state, storage, and bandwidth functions, each priced by (8). Flat while inputs
  are abundant; rising once the network's demand forces commodity prices up.

Consequently `c(n)` falls steeply (security amortisation), reaches a **broad
sweet spot**, then rises **gently** (commodity prices). It is **not** a symmetric
U, and its rising arm is an **elasticity** statement, not a block-size statement.

---

## Layer 4 — Equilibrium and contestability

Three interacting margins, all derived, none assumed:

1. **Hash allocation.** Hash providers solve (4) subject to contracts ⇒ the
   directed-hashrate distribution `{H_π}` ⇒ winner-take-all shares (6). Mobile
   hashrate ⇒ pools compete on fees ⇒ a contestable hash-supply market.
2. **Node configuration.** Each node solves make-or-buy and capacity for every
   `f ∈ F` to minimise (1) subject to (2); contestable entry bounds the rents any
   single function can earn (a function whose price exceeds the entrant's cost is
   undercut).
3. **Fee formation.** With heterogeneous node costs, the **marginal** included
   transaction is the one whose fee equals the highest in-equilibrium processing
   cost; contestability (free entry into each function and mobile hashrate) bounds
   the wedge between price and that marginal cost. This is where the
   resource-cost decomposition `p_j = ⟨ w + η + π , δ(a_j) ⟩` arises **as a
   result** — `w` marginal technology cost, `η` congestion/elasticity shadow
   price from (8), `π` the per-function contestability wedge — derived here from
   the multi-function firm, not borrowed.

---

## What the build must implement (and test)

- `Transaction` / `μ`: work-content vectors and their distribution (Layer 0.1).
- `Function`: `(δ_f, T_f, κ_f, Q_f, s_f)`, arbitrarily many (Layer 0.2).
- `Node`: a configuration over `F`; cost (1), capacity (2); heterogeneous.
- `HashProvider`: `(H_g, e_g, π_g, k_g)`, cost (3), mobility (4), contracts.
- `HashingSubsystem`: `G` (5), shares (6) — separate, tx-count-independent.
- `ProcessingSubsystem`: demand (7), elasticity prices (8).
- `cost_per_tx(n)`: equation (9) — the two separate terms and the curve.
- `equilibrium`: hash allocation, node configuration, fee formation (Layer 4).

## Addendum — the cost layer, rebuilt from primitives (`cost_layer.py`)

The first cut of §2.2 had a defect serious enough to call fraud: each resource was
collapsed to **one hand-picked unit price** `κ_f^0`, and the cost-vs-throughput
figure was **a single tuned curve** from one parameter set. A drawing, not a model.

The rebuilt cost layer derives **every** dimension from named physical / economic
primitives, each primitive a **free variable with an explicit wide range**, and
reports the figure as an **ensemble** over the full joint sweep — never one curve.

**Dimensions (each its own function, its own supply elasticity):**

| dimension | unit | κ⁰ derived from |
|---|---|---|
| storage media | $/byte | areal density (bit/in²), recording area, $/drive, drive lifetime, retention |
| storage power | $/(byte·s) | W/TB, $/kWh, retention |
| bandwidth | $/byte | $/Gbps transit, port $/Gbps, port lifetime, utilization, relay fanout |
| compute (exec + sig-verify) | $/op | $/server, lifetime, cores, W/core, $/kWh, ops/s |
| memory (UTXO + mempool DRAM) | $/(byte·s) | $/GB-DRAM, lifetime, W/GB, $/kWh, residency |
| state I/O (UTXO r/w) | $/access | device IOPS, $/device, lifetime, W, $/kWh |
| **hashing** (security, separate) | $/hash | ASIC J/TH, $/kWh |

**energy** `$/kWh` is the single shared primitive feeding every powered dimension
(storage power, compute, memory, state I/O, and hashing) — and only those.

**Per-transaction demand is logarithmic in `n` — validation uses Merkle trees.**
Treating per-tx demand as constant in `n` is the *linear-cost error*. It is not
constant: the block Merkle tree has `b = n·T` leaves (`T` = block time, a swept
primitive), so each transaction's inclusion-proof path has depth `log₂(n·T)`, and
the per-tx CPU-SHA256 work (priced at the compute primitive) is
`merkle_sha_ops_per_node · log₂(n·T)`. UTXO membership is a depth-`log₂(utxo_set_size)`
authenticated lookup with `utxo_set_size = n·utxo_window_s` (grows with cumulative
throughput), so per-tx state demand scales by `log₂(n·utxo_window_s)`. Demand
`δ̄_f(n)` is therefore a (logarithmic) function of `n`, on top of the elasticity.

Per-dimension price rises with **aggregate** demand `D_f(n)=n·δ̄_f(n)` through a
constant-elasticity supply curve `Q = A·P^ε ⇒ P=(Q/A)^{1/ε}`, giving
`κ_f(n)=κ_f^0·(D_f(n)/D_f^0)^{1/ε_f}`. Each `ε_f` and baseline `n0_f` is its own
free variable, swept — nothing is set to shape the curve. `ε_f→∞` ⇒ a flat
(perfectly elastic) input, leaving only the logarithmic demand growth.

    c(n) = G/n  +  Σ_{d∈ processing dims}  κ_d^0 · (D_d(n)/D_d^0)^{1/ε_d} · δ̄_d(n)
    D_d(n) = n · δ̄_d(n),   δ̄_d(n) logarithmic for compute & state I/O

Security `G = H·($/hash)` with `$/hash` from ASIC efficiency and electricity; `G`
carries **no `n`**, so security per tx is exactly `G/n` and falls as `1/n`.
Hashing is excluded from every processing dimension. There is **no LINEAR
(block-size) term**: the only `n`-dependence in processing is (i) logarithmic
Merkle/UTXO depth and (ii) the elasticity factor. The product is provably
**SUBLINEAR** — `proc(n_max)/proc(n_min)` is orders of magnitude below the linear
ratio `n_max/n_min` for every scenario (a checked invariant).

**The figure is the ensemble.** `test_scenarios.py` sweeps the full joint range,
evaluates `c(n)` over a 61-point grid `n∈[1,10¹²]` tx/s for every scenario, and
writes the **median and 10/90 envelope** (`ensemble.csv`, `ensemble.png`) plus the
primitive ranges (`primitives.csv`) and dimension derivations (`dimensions.csv`).
Every number is recreatable from the repo and the base seed alone.

**Cost-layer invariants checked on EVERY scenario (not by eye):** security `= G/n`
exactly and strictly falling as `1/n`; per-tx demand logarithmic in `n`; processing
monotone non-decreasing; under all-elastic, processing grows only logarithmically
(no LINEAR term); per-tx processing **SUBLINEAR** (`proc` ratio ≪ `n` ratio);
hashing ⟂ processing both ways; the derived object model reproduces the vectorised
`c(n)` exactly.

---

Tests must verify, at minimum: (i) hashing `G` is independent of `n` and of the
validation subsystem; (ii) changing a validation parameter never changes `G` and
vice versa (separation); (iii) winner-take-all shares sum to 1 and reduce to
`1/N` only under symmetry; (iv) heterogeneous nodes price the same transaction
differently and bind on different functions; (v) hash providers relocate to the
better pool when free and stay when contractually locked; (vi) the cost curve
falls then rises, with the rising arm controlled by elasticities `ε_f`; (vii) the
model runs unchanged for `|F| = 3` and `|F| = 1000`.
