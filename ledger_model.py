"""
ledger_model — a ground-up, first-principles model of the ledger economy.

Implements DESIGN.md.  Nothing here is borrowed from an existing model; every
relationship is derived from a primitive or is a free parameter.  The code is
general: it runs unchanged for 3 functions or 1000, for 1 node or thousands, for
symmetric or fully heterogeneous agents.  Two subsystems — hashing and
validation — are kept structurally separate, by construction.

Coordinate convention
----------------------
A transaction's work content is a vector over an open set of named coordinates
(e.g. "bytes", "sig_secp256k1", "op_hash", "utxo_read", ...).  Functions consume
these coordinates through linear demand maps (the base case); nonlinear maps are
supported via an optional callable.  Adding a coordinate or a function never
breaks anything.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Mapping
import numpy as np

Vector = Mapping[str, float]  # named work-content / demand vector


# --------------------------------------------------------------------------- #
# Layer 0.1 — transactions as work-content vectors, and their population
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TxType:
    """A transaction type = a point in work-content space ℝ^K_+ (named coords)."""
    name: str
    work: Dict[str, float]  # coordinate -> amount (e.g. {"bytes":300,"sig_secp256k1":1})


@dataclass
class Population:
    """A distribution μ over transaction types (heterogeneous tx mix)."""
    members: List[tuple[TxType, float]]  # (type, weight); weights need not sum to 1

    def expected_work(self) -> Dict[str, float]:
        """E_μ[a]: expected work-content vector over the mix."""
        tot = sum(w for _, w in self.members)
        if tot <= 0:
            raise ValueError("population weights must be positive")
        agg: Dict[str, float] = {}
        for tx, w in self.members:
            for k, v in tx.work.items():
                agg[k] = agg.get(k, 0.0) + (w / tot) * v
        return agg


# --------------------------------------------------------------------------- #
# Layer 0.2 — functions (separable microservices)
# --------------------------------------------------------------------------- #
@dataclass
class Function:
    """
    One separable node function f = (δ_f, T_f, κ_f, Q_f, s_f, ε_f).

    demand_coeffs : linear part of δ_f — maps work coordinates to f-resource units
                    consumed per transaction (δ_f(a) = Σ_k demand_coeffs[k]·a[k]).
    nonlinear     : optional δ_f override, δ_f(a, state) — for maps whose unit cost
                    grows with state (e.g. UTXO access vs. set size).
    unit_price0   : κ_f^0 — base USD per f-resource unit at baseline demand.
    capacity_unit : Q_f — max f-resource units per second per deployed unit.
    elasticity    : ε_f — supply elasticity of f's input (∞ ⇒ flat price).
    is_security    : True only for the hash-provision function (kept separate).
    demand_of_n    : optional δ̄_f(n) — PER-TRANSACTION demand as a function of
                     network throughput n.  This is how logarithmic validation
                     enters: Merkle inclusion-proof depth ~ log2(n·T) and UTXO
                     membership depth ~ log2(utxo_set_size(n)) make a tx's demand
                     grow (slowly) with n.  When None the per-tx demand is the
                     constant δ_f(a) from demand_coeffs (the abundant base case).
    """
    name: str
    demand_coeffs: Dict[str, float]
    unit_price0: float
    capacity_unit: float = float("inf")
    elasticity: float = float("inf")
    is_security: bool = False
    nonlinear: Optional[Callable[[Vector, float], float]] = None
    demand_of_n: Optional[Callable[[float], float]] = None

    def demand(self, work: Vector, state: float = 0.0) -> float:
        """δ_f(a): f-resource units consumed by a transaction with work `a`."""
        if self.nonlinear is not None:
            return float(self.nonlinear(work, state))
        return float(sum(self.demand_coeffs.get(k, 0.0) * work.get(k, 0.0)
                         for k in set(self.demand_coeffs) | set(work)))


# --------------------------------------------------------------------------- #
# Layer 1.1 — nodes (multi-function firms), heterogeneous by construction
# --------------------------------------------------------------------------- #
@dataclass
class Node:
    """
    A firm i performing a configuration over the function set F.

    price_mult : per-function multiplier on κ_f^0 capturing this node's technology
                 and make-or-buy choice (in-house efficient ⇒ <1; bought ⇒ provider
                 markup; default 1).  This is the source of heterogeneity.
    cap_mult   : per-function multiplier on Q_f (this node's deployed capacity).
    """
    name: str
    price_mult: Dict[str, float] = field(default_factory=dict)
    cap_mult: Dict[str, float] = field(default_factory=dict)

    def proc_cost(self, work: Vector, functions: List[Function]) -> float:
        """Eq. (1): c_proc^i(a) = Σ_{f∈F_proc} κ_f^i · δ_f(a)  (validation only)."""
        c = 0.0
        for f in functions:
            if f.is_security:
                continue  # hashing is NOT validation — excluded by construction
            kappa = f.unit_price0 * self.price_mult.get(f.name, 1.0)
            c += kappa * f.demand(work)
        return c

    def capacity(self, pop: Population, functions: List[Function]) -> float:
        """Eq. (2): n_max^i = min_f Q_f^i / E_μ[δ_f(a)] over processing functions."""
        ew = pop.expected_work()
        best = float("inf")
        for f in functions:
            if f.is_security:
                continue
            d = f.demand(ew)
            if d <= 0:
                continue
            q = f.capacity_unit * self.cap_mult.get(f.name, 1.0)
            best = min(best, q / d)
        return best


# --------------------------------------------------------------------------- #
# Layer 1.2 — hash providers (separate, mobile, contracted)
# --------------------------------------------------------------------------- #
@dataclass
class HashProvider:
    """
    A distinct supplier of the hash-provision function.

    hashrate : h_g  [hash/s]
    e        : e_g  [J/hash]   (energy intensity)
    elec     : π_g  [USD/J]    (electricity price)
    krent    : k_g  [USD/s]    (hash-capital rental)
    locked_to: pool name if contractually bound this term, else None (mobile)
    """
    name: str
    hashrate: float
    e: float
    elec: float
    krent: float
    locked_to: Optional[str] = None

    def cost_rate(self) -> float:
        """Eq. (3): G_g = h_g·e_g·π_g + k_g  — variable, tx-count-independent."""
        return self.hashrate * self.e * self.elec + self.krent

    def choose_pool(self, pools: Mapping[str, "Pool"]) -> str:
        """
        Eq. (4): pick the pool maximising net payoff, subject to a binding
        contract.  Net payoff per unit time = (offered reward share rate) −
        (pool fee) − (own hashing cost).  With a lock, stay put.
        """
        if self.locked_to is not None and self.locked_to in pools:
            return self.locked_to
        my_cost = self.cost_rate()
        best_pool, best_net = None, -float("inf")
        for name, pool in pools.items():
            net = pool.reward_rate * (1.0 - pool.fee) - my_cost
            if net > best_net:
                best_net, best_pool = net, name
        return best_pool


@dataclass
class Pool:
    """
    A pool = a node that has outsourced hash provision and competes for hashrate.

    reward_rate : block-reward value flow the pool can offer hashers [USD/s]
    fee         : pool fee fraction it skims from hashers' reward
    """
    name: str
    reward_rate: float
    fee: float


# --------------------------------------------------------------------------- #
# Layer 2.1 — hashing / security subsystem (separate)
# --------------------------------------------------------------------------- #
@dataclass
class HashingSubsystem:
    """Separate subsystem: security expenditure and winner-take-all shares.

    Allocation of providers to pools is resolved by provider mobility/contracts.
    Nothing in this subsystem references transaction count or the validation
    subsystem — that separation is the whole point.
    """
    providers: List[HashProvider]
    pools: Dict[str, Pool] = field(default_factory=dict)

    def allocate(self) -> Dict[str, float]:
        """Directed-hashrate per pool H_π after each provider chooses (Eq. 4/6)."""
        H: Dict[str, float] = {name: 0.0 for name in self.pools}
        if not self.pools:
            # no pools: every provider mines for itself; share = own hashrate
            return {g.name: g.hashrate for g in self.providers}
        for g in self.providers:
            choice = g.choose_pool(self.pools)
            H[choice] = H.get(choice, 0.0) + g.hashrate
        return H

    def security_expenditure(self) -> float:
        """Eq. (5): G = Σ_g G_g — VARIABLE, INDEPENDENT of transaction count."""
        return float(sum(g.cost_rate() for g in self.providers))

    def win_shares(self) -> Dict[str, float]:
        """Eq. (6): p = H_·/H.  Symmetric ⇒ 1/N; asymmetric ⇒ proportional."""
        H = self.allocate()
        total = sum(H.values())
        if total <= 0:
            raise ValueError("total hashrate must be positive")
        return {k: v / total for k, v in H.items()}


# --------------------------------------------------------------------------- #
# Layer 2.2 — validation / processing subsystem (separate)
# --------------------------------------------------------------------------- #
@dataclass
class ProcessingSubsystem:
    """Separate subsystem: per-transaction processing cost with elasticity prices.

    References transaction throughput and work content only — never hashrate or
    the security subsystem.
    """
    functions: List[Function]
    pop: Population
    demand_baseline: Dict[str, float] = field(default_factory=dict)  # D_f^0 per function
    baseline_n: float = 1.0  # reference throughput defining "abundant supply" D_f^0

    def __post_init__(self):
        # Precompute E_μ[δ_f(a)] once per function (the constant base case).
        self._procf = [f for f in self.functions if not f.is_security]
        ew = self.pop.expected_work()
        self._dbar = {f.name: f.demand(ew) for f in self._procf}
        # D_f^0 defaults to demand created at baseline_n (the abundant-supply
        # reference): at n = baseline_n price = κ_f^0; scarcity lifts it via (8).
        if not self.demand_baseline:
            self.demand_baseline = {f.name: self.baseline_n * self._demand(f, self.baseline_n)
                                    for f in self._procf}

    def _proc_functions(self) -> List[Function]:
        return self._procf

    def _demand(self, f: Function, n: float) -> float:
        """Per-transaction demand δ̄_f at throughput n.  Logarithmic when the
        function declares demand_of_n (Merkle / UTXO depth); constant otherwise."""
        if f.demand_of_n is not None:
            return float(f.demand_of_n(n))
        return self._dbar[f.name]

    def aggregate_demand(self, n: float) -> Dict[str, float]:
        """Eq. (7'): D_f(n) = n · δ̄_f(n).  δ̄_f(n) may itself grow (logarithmically)
        with n through Merkle / UTXO authentication depth."""
        return {f.name: n * self._demand(f, n) for f in self._procf}

    def unit_price(self, f: Function, n: float) -> float:
        """Eq. (8): κ_f(n) = κ_f^0 · (D_f(n)/D_f^0)^{1/ε_f}.  ε=∞ ⇒ flat price.

        D_f(n)=n·δ̄_f(n); when δ̄_f grows with n the input is priced on its
        (larger) aggregate demand — elasticity on top of logarithmic demand."""
        if not np.isfinite(f.elasticity):
            return f.unit_price0
        D = n * self._demand(f, n)
        D0 = self.demand_baseline.get(f.name, D if D > 0 else 1.0)
        if D0 <= 0:
            D0 = 1.0
        return f.unit_price0 * (D / D0) ** (1.0 / f.elasticity)

    def cost_per_tx(self, n: float) -> float:
        """Processing term of Eq. (9): Σ_{f∈F_proc} κ_f(n) · δ̄_f(n).  Per-tx demand
        δ̄_f(n) is logarithmic in n (Merkle/UTXO depth); price κ_f(n) adds the
        commodity supply elasticity.  The product is provably SUBLINEAR in n."""
        return float(sum(self.unit_price(f, n) * self._demand(f, n)
                         for f in self._procf))


# --------------------------------------------------------------------------- #
# Layer 3 — the per-transaction cost and the curve (the two SEPARATE terms)
# --------------------------------------------------------------------------- #
@dataclass
class LedgerEconomy:
    hashing: HashingSubsystem
    processing: ProcessingSubsystem

    def security_per_tx(self, n: float) -> float:
        """G/n — fixed-hashing expenditure spread over n txs; falls as 1/n."""
        return self.hashing.security_expenditure() / n

    def processing_per_tx(self, n: float) -> float:
        return self.processing.cost_per_tx(n)

    def cost_per_tx(self, n: float) -> float:
        """Eq. (9): c(n) = G/n + ⟨κ(n), δ̄⟩ — security ⟂ processing, by construction."""
        return self.security_per_tx(n) + self.processing_per_tx(n)
