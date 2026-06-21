"""
cost_layer — the per-transaction COST layer, rebuilt from physical/economic
primitives.  Nothing here is a hand-picked unit price and no number is chosen to
make the cost-vs-throughput curve look any particular way.

The old defect this module replaces
------------------------------------
The previous cost layer collapsed each resource to ONE tuned `unit_price0`
(a magic $/byte, $/op, ...), and the cost-vs-throughput figure was a single
curve from one tuned parameter set.  That is not a model, it is a drawing.

What this module does instead
-----------------------------
Every cost dimension's base unit price kappa^0 is DERIVED from named physical /
economic primitives (areal density, $/drive, W/TB, $/Gbps, ops/s, J/TH, $/kWh,
...).  Each primitive is a FREE VARIABLE with an explicit, wide range (see
PRIMITIVES below).  Each dimension carries its OWN supply elasticity, itself a
free variable.  The scenario harness sweeps the full joint range; the figure is
the ENSEMBLE (median + 10/90 envelope) over that sweep, never one curve.

Dimensions (REQUIREMENT 1 — all present, none omitted)
------------------------------------------------------
  storage_media   disk capital      $/byte        <- areal density, $/drive, lifetime
  storage_power   disk resident     $/(byte*s)    <- W/TB, $/kWh
  bandwidth       network transit   $/byte        <- $/Gbps transit, port $, utilization
  compute         exec + sigverify  $/op          <- $/(core*hour) [from $/server,
                                                      lifetime, cores, W/core, $/kWh], ops/s
  memory          DRAM UTXO+mempool $/(byte*s)    <- $/GB-DRAM, lifetime, W/GB, $/kWh
  state_io        UTXO read/write   $/access      <- device IOPS, $/device, lifetime, W, $/kWh
  (energy         $/kWh)            shared primitive feeding every powered dimension
  hashing         proof-of-work     $/hash        <- ASIC J/TH, $/kWh   (SECURITY, separate)

The hashing dimension feeds the SECURITY expenditure G only.  It is independent
of transaction count and is excluded from every processing dimension, so the
per-transaction security cost is exactly G/n and the processing dimensions never
see hashing.  There is no block-size term anywhere: processing depends on n only
through each dimension's (n/n0)^(1/eps) commodity-supply elasticity.

Derivation: a constant-elasticity supply curve  Q = A * P^eps  =>  P = (Q/A)^(1/eps),
so kappa_f(n) = kappa_f^0 * (D_f(n)/D_f^0)^(1/eps_f) with D_f(n)=n*demand_f linear
in n; D_f(n)/D_f^0 = n/n0_f.  eps -> inf gives a flat (perfectly elastic) input.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import csv
import numpy as np

from ledger_model import (TxType, Population, Function, HashProvider,
                          HashingSubsystem, ProcessingSubsystem, LedgerEconomy)

# --------------------------------------------------------------------------- #
# physical constants (definitional unit conversions only — NOT model choices)
# --------------------------------------------------------------------------- #
J_PER_KWH   = 3.6e6              # 1 kWh = 3.6e6 joule
S_PER_YR    = 365.25 * 24 * 3600
S_PER_MONTH = S_PER_YR / 12.0
HR_PER_YR   = 365.25 * 24       # 8766
BIT_PER_BYTE = 8.0
BYTE_PER_TB  = 1e12
BYTE_PER_GB  = 1e9
HASH_PER_TH  = 1e12

# elasticity sampling: each dimension's own supply elasticity is a free variable.
# With probability P_INF the input is perfectly elastic (eps = inf, flat price);
# otherwise eps is drawn log-uniformly in [EPS_LO, EPS_HI].  Nothing here is tuned
# to a target curve shape.
P_INF  = 0.30
EPS_LO = 1.5
EPS_HI = 25.0
# baseline throughput n0_f (where commodity supply is "abundant", kappa = kappa^0)
# is itself a free variable, sampled independently per dimension.
N0_LO, N0_HI = 1.0, 1e6

# default throughput grid for the cost-vs-throughput curve / ensemble
NS_DEFAULT = np.logspace(0.0, 12.0, 61)


# --------------------------------------------------------------------------- #
# PRIMITIVE REGISTRY — every free variable, its wide range, its units.
# scale: 'log' (log-uniform), 'lin' (uniform), 'elasticity' (inf w.p. P_INF else
# log-uniform [EPS_LO,EPS_HI]).  This table is the audit trail for "no number was
# picked": it is written verbatim to primitives.csv.
# --------------------------------------------------------------------------- #
# name: (group, unit, scale, lo, hi, description)
PRIMITIVES: Dict[str, Tuple[str, str, str, float, float, str]] = {
    # ---- shared energy primitive ----
    "energy_price_usd_per_kwh": ("shared", "USD/kWh", "lin", 0.02, 0.50,
        "electricity price; the single shared primitive feeding every powered dimension"),

    # ---- storage: disk media (capital, $/byte) ----
    "areal_density_bit_per_in2": ("storage", "bit/in^2", "log", 1e11, 5e12,
        "HDD areal recording density"),
    "disk_recording_area_in2":   ("storage", "in^2", "log", 20.0, 400.0,
        "total recording area per drive (platters x usable area)"),
    "price_per_drive_usd":       ("storage", "USD/drive", "log", 40.0, 800.0,
        "purchase price of one drive"),
    "drive_lifetime_yr":         ("storage", "yr", "lin", 2.0, 10.0,
        "service life of a drive before replacement"),
    "data_retention_yr":         ("storage", "yr", "log", 0.25, 10.0,
        "how long a stored byte resides (media replacement horizon & resident-power window)"),
    # ---- storage: resident power ($/(byte*s)) ----
    "storage_w_per_tb":          ("storage", "W/TB", "log", 0.05, 10.0,
        "resident power draw of disk per TB stored"),

    # ---- bandwidth ($/byte) ----
    "transit_usd_per_gbps_month": ("bandwidth", "USD/(Gbps*month)", "log", 30.0, 3000.0,
        "IP transit price per Gbps per month"),
    "port_usd_per_gbps":          ("bandwidth", "USD/Gbps", "log", 5.0, 500.0,
        "switch/router port capital per Gbps of capacity"),
    "port_lifetime_yr":           ("bandwidth", "yr", "lin", 2.0, 8.0,
        "service life of network port hardware"),
    "link_utilization":           ("bandwidth", "fraction", "lin", 0.05, 0.80,
        "average link utilisation (delivered bytes / capacity)"),
    "relay_fanout":               ("bandwidth", "peers", "log", 1.0, 32.0,
        "number of peers a transaction is relayed to (bandwidth demand multiplier)"),

    # ---- compute ($/op): script execution + signature verification ----
    "server_usd":           ("compute", "USD/server", "log", 500.0, 30000.0,
        "purchase price of a compute server"),
    "server_lifetime_yr":   ("compute", "yr", "lin", 2.0, 6.0,
        "service life of a compute server"),
    "cores_per_server":     ("compute", "cores", "log", 8.0, 256.0,
        "usable cores per server"),
    "w_per_core":           ("compute", "W/core", "log", 1.0, 25.0,
        "power draw per core under load"),
    "ops_per_s_per_core":   ("compute", "op/s/core", "log", 1e8, 2e10,
        "validation ops per second per core (script ops + sig-verify ops)"),

    # ---- memory ($/(byte*s)): DRAM for UTXO set + mempool ----
    "dram_usd_per_gb":     ("memory", "USD/GB", "log", 1.0, 25.0,
        "DRAM price per GB"),
    "dram_lifetime_yr":    ("memory", "yr", "lin", 2.0, 8.0,
        "service life of DRAM before replacement"),
    "dram_w_per_gb":       ("memory", "W/GB", "log", 0.05, 0.70,
        "DRAM power draw per GB"),
    "mem_residency_s":     ("memory", "s", "log", 1.0, 1e7,
        "how long a transaction's UTXO/mempool footprint resides in DRAM"),

    # ---- state I/O ($/access): UTXO read/write ----
    "ssd_iops":          ("state_io", "access/s", "log", 1e3, 1e6,
        "random IOPS of the state device"),
    "ssd_usd":           ("state_io", "USD/device", "log", 40.0, 1500.0,
        "purchase price of the state device"),
    "ssd_lifetime_yr":   ("state_io", "yr", "lin", 2.0, 6.0,
        "service life of the state device"),
    "ssd_w":             ("state_io", "W", "log", 0.5, 12.0,
        "power draw of the state device under load"),

    # ---- hashing ($/hash): proof-of-work SECURITY subsystem (separate) ----
    "asic_j_per_th":         ("hashing", "J/TH", "log", 5.0, 500.0,
        "ASIC energy efficiency (joules per terahash)"),
    "network_hashrate_hps":  ("hashing", "hash/s", "log", 1e15, 2e22,
        "total network hashrate (security level chosen independently of tx count)"),

    # ---- per-transaction workload demands (physical, free) ----
    "tx_bytes":               ("workload", "byte/tx", "log", 200.0, 200000.0,
        "serialized transaction size (feeds storage media, storage power, bandwidth)"),
    "compute_ops_per_tx":     ("workload", "op/tx", "log", 1e4, 1e8,
        "validation ops per transaction (script execution + signature verification)"),
    "state_accesses_per_tx":  ("workload", "access/tx", "log", 1.0, 500.0,
        "UTXO reads + writes per transaction"),
    "mem_bytes_per_tx":       ("workload", "byte/tx", "log", 50.0, 5000.0,
        "UTXO/mempool DRAM footprint per transaction"),

    # ---- validation STRUCTURE: makes per-tx demand LOGARITHMIC in n ----
    "block_time_s":            ("validation", "s", "log", 1.0, 3600.0,
        "block interval T; the block Merkle tree has b=n*T leaves, depth log2(n*T)"),
    "merkle_sha_ops_per_node": ("validation", "op/node", "log", 1.0, 8.0,
        "SHA256 ops to hash one Merkle inclusion-path node (priced at the compute primitive)"),
    "utxo_window_s":           ("validation", "s", "log", 1e3, 1e9,
        "effective accumulation window: utxo_set_size = n*utxo_window_s (grows with cumulative throughput)"),

    # ---- supply curves: each dimension's OWN elasticity and abundance baseline ----
    "eps_storage_media": ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of disk media"),
    "eps_storage_power": ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of disk resident power"),
    "eps_bandwidth":     ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of network bandwidth"),
    "eps_compute":       ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of compute"),
    "eps_memory":        ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of DRAM"),
    "eps_state_io":      ("supply", "elasticity", "elasticity", EPS_LO, EPS_HI,
        "supply elasticity of state I/O"),
    "n0_storage_media":  ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (disk media)"),
    "n0_storage_power":  ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (disk power)"),
    "n0_bandwidth":      ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (bandwidth)"),
    "n0_compute":        ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (compute)"),
    "n0_memory":         ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (memory)"),
    "n0_state_io":       ("supply", "tx/s", "log", N0_LO, N0_HI, "abundance baseline n0 (state I/O)"),
}

# the six processing dimensions, in order (energy is shared; hashing is security)
PROC_DIMS = ["storage_media", "storage_power", "bandwidth",
             "compute", "memory", "state_io"]


# --------------------------------------------------------------------------- #
# sampling — draw every primitive as a free variable from its range
# --------------------------------------------------------------------------- #
def _draw(rng, scale: str, lo: float, hi: float) -> float:
    if scale == "elasticity":
        if rng.random() < P_INF:
            return float("inf")
        return float(10.0 ** rng.uniform(np.log10(EPS_LO), np.log10(EPS_HI)))
    if scale == "log":
        return float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return float(rng.uniform(lo, hi))  # 'lin'


def sample_primitives(rng) -> Dict[str, float]:
    """Draw one full joint sample of every primitive from its declared range."""
    out: Dict[str, float] = {}
    for name, (_grp, _unit, scale, lo, hi, _desc) in PRIMITIVES.items():
        out[name] = _draw(rng, scale, lo, hi)
    return out


# --------------------------------------------------------------------------- #
# derivation — physical/economic primitives -> base unit price kappa^0 per dim
# --------------------------------------------------------------------------- #
@dataclass
class DimSpec:
    name: str
    coord: str            # work-content coordinate this dimension consumes
    natural_unit: str     # unit of kappa^0
    kappa0: float         # DERIVED base unit price
    dem: object           # per-tx demand as a function of n: dem(n) -> float/array
    eps: float            # own supply elasticity
    n0: float             # abundance baseline throughput
    demand_label: str     # human-readable per-tx demand expression


def _usd_per_joule(prim) -> float:
    return prim["energy_price_usd_per_kwh"] / J_PER_KWH


def _const_demand(value: float):
    """A per-tx demand that does not depend on n (the abundant base case)."""
    return lambda n, _v=value: _v * np.ones_like(np.asarray(n, dtype=float))


def _merkle_demand(base_ops: float, sha_per_node: float, block_time_s: float):
    """Per-tx compute demand = constant ops + Merkle inclusion-path work.
    The block tree has b=n*T leaves, so each tx's proof path has depth log2(n*T)
    nodes, each costing sha_per_node SHA256 ops (priced at the compute primitive)."""
    return lambda n, _b=base_ops, _s=sha_per_node, _T=block_time_s: \
        _b + _s * np.log2(np.maximum(2.0, np.asarray(n, dtype=float) * _T))


def _utxo_demand(base_accesses: float, utxo_window_s: float):
    """Per-tx state demand = accesses x authenticated-lookup depth.
    UTXO membership is a depth-log2(utxo_set_size) authenticated lookup, and
    utxo_set_size = n*utxo_window_s grows with cumulative throughput."""
    return lambda n, _a=base_accesses, _w=utxo_window_s: \
        _a * np.log2(np.maximum(2.0, np.asarray(n, dtype=float) * _w))


def derive_dimensions(prim: Dict[str, float]) -> List[DimSpec]:
    """Compute every processing dimension's kappa^0 from primitives (no number is
    chosen; each is an arithmetic consequence of the sampled primitives).  Per-tx
    DEMAND is now a function of n: compute and state I/O grow logarithmically via
    Merkle inclusion-path depth and UTXO membership depth respectively."""
    upj = _usd_per_joule(prim)

    # storage media — capital $/byte
    capacity_bytes = prim["areal_density_bit_per_in2"] * prim["disk_recording_area_in2"] / BIT_PER_BYTE
    media_usd_per_byte = (prim["price_per_drive_usd"] / capacity_bytes) \
        * (prim["data_retention_yr"] / prim["drive_lifetime_yr"])

    # storage power — resident $/(byte*s), charged over the retention window
    storage_power_usd_per_byte_s = (prim["storage_w_per_tb"] / BYTE_PER_TB) * upj
    storage_power_usd_per_byte = storage_power_usd_per_byte_s * (prim["data_retention_yr"] * S_PER_YR)

    # bandwidth — $/byte
    usd_per_gbps_s = prim["transit_usd_per_gbps_month"] / S_PER_MONTH \
        + prim["port_usd_per_gbps"] / (prim["port_lifetime_yr"] * S_PER_YR)
    bytes_per_s_per_gbps = (1e9 / BIT_PER_BYTE) * prim["link_utilization"]
    bandwidth_usd_per_byte = usd_per_gbps_s / bytes_per_s_per_gbps

    # compute — $/op
    capital_usd_per_core_hr = (prim["server_usd"] / (prim["server_lifetime_yr"] * HR_PER_YR)) \
        / prim["cores_per_server"]
    power_usd_per_core_hr = (prim["w_per_core"] / 1000.0) * prim["energy_price_usd_per_kwh"]
    usd_per_core_hr = capital_usd_per_core_hr + power_usd_per_core_hr
    compute_usd_per_op = usd_per_core_hr / (prim["ops_per_s_per_core"] * 3600.0)

    # memory — $/(byte*s), charged over DRAM residency
    mem_capital_usd_per_byte_s = (prim["dram_usd_per_gb"] / BYTE_PER_GB) \
        / (prim["dram_lifetime_yr"] * S_PER_YR)
    mem_power_usd_per_byte_s = (prim["dram_w_per_gb"] / BYTE_PER_GB) * upj
    memory_usd_per_byte = (mem_capital_usd_per_byte_s + mem_power_usd_per_byte_s) \
        * prim["mem_residency_s"]

    # state I/O — $/access
    io_capital_usd_per_access = prim["ssd_usd"] / (prim["ssd_iops"] * prim["ssd_lifetime_yr"] * S_PER_YR)
    io_power_usd_per_access = (prim["ssd_w"] / prim["ssd_iops"]) * upj
    state_io_usd_per_access = io_capital_usd_per_access + io_power_usd_per_access

    return [
        DimSpec("storage_media", "stored_bytes",   "USD/byte",   media_usd_per_byte,
                _const_demand(prim["tx_bytes"]), prim["eps_storage_media"], prim["n0_storage_media"],
                "tx_bytes"),
        DimSpec("storage_power", "resident_bytes", "USD/byte",   storage_power_usd_per_byte,
                _const_demand(prim["tx_bytes"]), prim["eps_storage_power"], prim["n0_storage_power"],
                "tx_bytes"),
        DimSpec("bandwidth",     "relayed_bytes",  "USD/byte",   bandwidth_usd_per_byte,
                _const_demand(prim["tx_bytes"] * prim["relay_fanout"]),
                prim["eps_bandwidth"], prim["n0_bandwidth"], "tx_bytes*relay_fanout"),
        DimSpec("compute",       "compute_ops",    "USD/op",     compute_usd_per_op,
                _merkle_demand(prim["compute_ops_per_tx"], prim["merkle_sha_ops_per_node"],
                               prim["block_time_s"]),
                prim["eps_compute"], prim["n0_compute"],
                "compute_ops_per_tx + merkle_sha_ops_per_node*log2(n*block_time_s)"),
        DimSpec("memory",        "mem_bytes",      "USD/byte",   memory_usd_per_byte,
                _const_demand(prim["mem_bytes_per_tx"]), prim["eps_memory"], prim["n0_memory"],
                "mem_bytes_per_tx"),
        DimSpec("state_io",      "state_accesses", "USD/access", state_io_usd_per_access,
                _utxo_demand(prim["state_accesses_per_tx"], prim["utxo_window_s"]),
                prim["eps_state_io"], prim["n0_state_io"],
                "state_accesses_per_tx * log2(n*utxo_window_s)"),
    ]


def usd_per_hash(prim: Dict[str, float]) -> float:
    """$/hash from ASIC efficiency (J/TH) and electricity ($/kWh)."""
    j_per_hash = prim["asic_j_per_th"] / HASH_PER_TH
    return j_per_hash * _usd_per_joule(prim)


def security_G(prim: Dict[str, float]) -> float:
    """Security expenditure G [USD/s] = network hashrate * $/hash.  Independent of
    transaction count, by construction (no n appears)."""
    return prim["network_hashrate_hps"] * usd_per_hash(prim)


# --------------------------------------------------------------------------- #
# the cost curve — vectorised over a throughput grid (fast path for ensemble)
# --------------------------------------------------------------------------- #
def curve(prim: Dict[str, float], ns: np.ndarray = NS_DEFAULT):
    """Return (security, processing, total) arrays over ns.

        c(n) = G/n  +  sum_d kappa_d^0 * (D_d(n)/D_d^0)^(1/eps_d) * dbar_d(n)
        D_d(n) = n * dbar_d(n),   dbar_d(n) per-tx demand (logarithmic for
        compute & state I/O via Merkle / UTXO depth; constant otherwise)

    Security falls as 1/n.  Processing grows through (a) logarithmic per-tx demand
    and (b) the per-dimension commodity-supply elasticities — and is provably
    SUBLINEAR in n.  There is no LINEAR (block-size) term anywhere."""
    ns = np.asarray(ns, dtype=float)
    dims = derive_dimensions(prim)
    proc = np.zeros_like(ns, dtype=float)
    for d in dims:
        dem_n = np.asarray(d.dem(ns), dtype=float)
        dem0 = float(d.dem(d.n0))
        D = ns * dem_n
        D0 = d.n0 * dem0
        exp = 0.0 if not np.isfinite(d.eps) else 1.0 / d.eps
        kappa = d.kappa0 * (D / D0) ** exp
        proc = proc + kappa * dem_n
    sec = security_G(prim) / ns
    return sec, proc, sec + proc


def processing_inputs_elastic(prim: Dict[str, float], ns: np.ndarray = NS_DEFAULT) -> np.ndarray:
    """Processing with every input perfectly elastic (eps -> inf): the elasticity
    rise is removed, so the ONLY remaining n-dependence is the LOGARITHMIC per-tx
    demand (Merkle / UTXO depth).  Must therefore grow at most logarithmically —
    the operational meaning of 'no linear block-size term'."""
    ns = np.asarray(ns, dtype=float)
    dims = derive_dimensions(prim)
    proc = np.zeros_like(ns, dtype=float)
    for d in dims:
        proc = proc + d.kappa0 * np.asarray(d.dem(ns), dtype=float)
    return proc


def sublinearity_ratio(prim: Dict[str, float], ns: np.ndarray = NS_DEFAULT) -> float:
    """sublinearity = [proc(n_max)/proc(n_min)] / [n_max/n_min].

    Linear cost would give 1.0; the model is SUBLINEAR so this is << 1 (orders of
    magnitude below linear).  Returned per scenario for the sublinearity invariant
    and report."""
    ns = np.asarray(ns, dtype=float)
    _, proc, _ = curve(prim, ns)
    n_ratio = ns[-1] / ns[0]
    proc_ratio = proc[-1] / proc[0]
    return float(proc_ratio / n_ratio)


# --------------------------------------------------------------------------- #
# object path — build a derived LedgerEconomy (every number from primitives)
# --------------------------------------------------------------------------- #
def build_functions(prim: Dict[str, float]) -> List[Function]:
    """The six processing dimensions as Functions with DERIVED unit prices, each
    its OWN elasticity, and an n-dependent (logarithmic) per-tx demand, plus one
    separate (security) hashing function."""
    dims = derive_dimensions(prim)
    F = [Function(d.name, {d.coord: 1.0}, unit_price0=d.kappa0, elasticity=d.eps,
                  demand_of_n=d.dem)
         for d in dims]
    F.append(Function("hash_provision", {}, unit_price0=0.0, is_security=True))
    return F


def build_population(prim: Dict[str, float]) -> Population:
    # work content is a placeholder: per-tx demand is supplied by each function's
    # demand_of_n (logarithmic in n), not by the static work vector.
    dims = derive_dimensions(prim)
    work = {d.coord: 1.0 for d in dims}
    return Population([(TxType("tx", work), 1.0)])


def build_security_provider(prim: Dict[str, float]) -> HashProvider:
    """A single hash provider whose cost rate IS G: hashrate * (J/hash) * ($/J)."""
    return HashProvider("network", hashrate=prim["network_hashrate_hps"],
                        e=prim["asic_j_per_th"] / HASH_PER_TH,
                        elec=_usd_per_joule(prim), krent=0.0)


def build_economy(prim: Dict[str, float]):
    """Assemble a fully-derived LedgerEconomy.  Returns (econ, dims, G)."""
    dims = derive_dimensions(prim)
    F = build_functions(prim)
    pop = build_population(prim)
    # baseline aggregate demand D_f^0 = n0_f * dbar_f(n0_f) (dbar may be log in n)
    demand_baseline = {d.name: d.n0 * float(d.dem(d.n0)) for d in dims}
    proc = ProcessingSubsystem(F, pop, demand_baseline=demand_baseline)
    hashing = HashingSubsystem([build_security_provider(prim)], pools={})
    econ = LedgerEconomy(hashing, proc)
    return econ, dims, security_G(prim)


# --------------------------------------------------------------------------- #
# ensemble — median + 10/90 envelope of c(n) across the full sweep
# --------------------------------------------------------------------------- #
def ensemble(rng, n_samples: int, ns: np.ndarray = NS_DEFAULT) -> Dict[str, np.ndarray]:
    """Sweep `n_samples` joint primitive draws; return percentile envelopes."""
    C = np.empty((n_samples, len(ns)), dtype=float)
    S = np.empty((n_samples, len(ns)), dtype=float)
    P = np.empty((n_samples, len(ns)), dtype=float)
    for i in range(n_samples):
        prim = sample_primitives(rng)
        s, p, c = curve(prim, ns)
        S[i], P[i], C[i] = s, p, c
    return summarize_ensemble(ns, C, S, P)


def summarize_ensemble(ns, C, S, P) -> Dict[str, np.ndarray]:
    return {
        "n": np.asarray(ns, dtype=float),
        "c_p10":   np.percentile(C, 10, axis=0),
        "c_median": np.percentile(C, 50, axis=0),
        "c_p90":   np.percentile(C, 90, axis=0),
        "sec_p10":  np.percentile(S, 10, axis=0),
        "sec_median": np.percentile(S, 50, axis=0),
        "sec_p90":  np.percentile(S, 90, axis=0),
        "proc_p10": np.percentile(P, 10, axis=0),
        "proc_median": np.percentile(P, 50, axis=0),
        "proc_p90": np.percentile(P, 90, axis=0),
        "n_scenarios": np.full(len(ns), C.shape[0], dtype=float),
    }


# --------------------------------------------------------------------------- #
# CSV / PNG writers — every number recreatable from the repo alone
# --------------------------------------------------------------------------- #
def write_primitives_csv(path: str = "primitives.csv") -> str:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["primitive", "group", "unit", "scale", "range_lo", "range_hi",
                    "description"])
        for name, (grp, unit, scale, lo, hi, desc) in PRIMITIVES.items():
            if scale == "elasticity":
                lo_s = f"{EPS_LO:g}"; hi_s = f"{EPS_HI:g}"
                desc = desc + f" (perfectly elastic, eps=inf, with probability {P_INF:g}; " \
                              f"otherwise log-uniform in [{EPS_LO:g},{EPS_HI:g}])"
            else:
                lo_s = f"{lo:g}"; hi_s = f"{hi:g}"
            w.writerow([name, grp, unit, scale, lo_s, hi_s, desc])
    return path


def write_dimensions_csv(path: str = "dimensions.csv") -> str:
    rows = [
        ("storage_media", "USD/byte", "stored_bytes", "tx_bytes",
         "(price_per_drive / (areal_density*recording_area/8)) * (retention_yr/drive_lifetime_yr)",
         "areal_density_bit_per_in2; disk_recording_area_in2; price_per_drive_usd; drive_lifetime_yr; data_retention_yr",
         "eps_storage_media", "n0_storage_media"),
        ("storage_power", "USD/byte", "resident_bytes", "tx_bytes",
         "(storage_w_per_tb/1e12)*( $/kWh /3.6e6 ) * (retention_yr*S_PER_YR)",
         "storage_w_per_tb; energy_price_usd_per_kwh; data_retention_yr",
         "eps_storage_power", "n0_storage_power"),
        ("bandwidth", "USD/byte", "relayed_bytes", "tx_bytes*relay_fanout",
         "(transit_usd_per_gbps_month/S_PER_MONTH + port_usd_per_gbps/(port_lifetime_yr*S_PER_YR)) / ((1e9/8)*link_utilization)",
         "transit_usd_per_gbps_month; port_usd_per_gbps; port_lifetime_yr; link_utilization; relay_fanout",
         "eps_bandwidth", "n0_bandwidth"),
        ("compute", "USD/op", "compute_ops", "compute_ops_per_tx + merkle_sha_ops_per_node*log2(n*block_time_s)  [LOG in n: Merkle path]",
         "((server_usd/(server_lifetime_yr*8766))/cores_per_server + (w_per_core/1000)*$/kWh) / (ops_per_s_per_core*3600)",
         "server_usd; server_lifetime_yr; cores_per_server; w_per_core; ops_per_s_per_core; energy_price_usd_per_kwh; merkle_sha_ops_per_node; block_time_s",
         "eps_compute", "n0_compute"),
        ("memory", "USD/byte", "mem_bytes", "mem_bytes_per_tx",
         "((dram_usd_per_gb/1e9)/(dram_lifetime_yr*S_PER_YR) + (dram_w_per_gb/1e9)*($/kWh/3.6e6)) * mem_residency_s",
         "dram_usd_per_gb; dram_lifetime_yr; dram_w_per_gb; mem_residency_s; energy_price_usd_per_kwh",
         "eps_memory", "n0_memory"),
        ("state_io", "USD/access", "state_accesses", "state_accesses_per_tx * log2(n*utxo_window_s)  [LOG in n: UTXO membership depth]",
         "ssd_usd/(ssd_iops*ssd_lifetime_yr*S_PER_YR) + (ssd_w/ssd_iops)*($/kWh/3.6e6)",
         "ssd_iops; ssd_usd; ssd_lifetime_yr; ssd_w; energy_price_usd_per_kwh; utxo_window_s",
         "eps_state_io", "n0_state_io"),
        ("hashing[SECURITY]", "USD/hash", "(feeds G, not processing)", "network_hashrate_hps",
         "G = network_hashrate_hps * (asic_j_per_th/1e12)*($/kWh/3.6e6);  c_security(n)=G/n",
         "asic_j_per_th; network_hashrate_hps; energy_price_usd_per_kwh",
         "(n-independent)", "(n-independent)"),
    ]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dimension", "natural_unit", "demand_coord", "demand_per_tx",
                    "kappa0_derivation", "primitives_used", "elasticity_param", "baseline_n0_param"])
        for r in rows:
            w.writerow(list(r))
    return path


def write_ensemble_csv(summary: Dict[str, np.ndarray], path: str = "ensemble.csv") -> str:
    cols = ["n", "c_p10", "c_median", "c_p90",
            "sec_p10", "sec_median", "sec_p90",
            "proc_p10", "proc_median", "proc_p90", "n_scenarios"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(len(summary["n"])):
            w.writerow([f"{summary[c][i]:.10g}" for c in cols])
    return path


def write_ensemble_png(summary: Dict[str, np.ndarray], path: str = "ensemble.png") -> str:
    """Render the ensemble figure if matplotlib is available; else return ""."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    n = summary["n"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.fill_between(n, summary["c_p10"], summary["c_p90"], alpha=0.25,
                    color="#3b6", label="c(n) 10–90% envelope")
    ax.plot(n, summary["c_median"], color="#163", lw=2, label="c(n) median")
    ax.plot(n, summary["sec_median"], color="#c33", lw=1.4, ls="--",
            label="security median  G/n  (falls as 1/n)")
    ax.plot(n, summary["proc_median"], color="#36c", lw=1.4, ls=":",
            label="processing median (log demand × elasticities; SUBLINEAR)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("throughput n  [tx / s]")
    ax.set_ylabel("cost per transaction  c(n)  [USD/tx]")
    ax.set_title(f"Per-transaction cost ensemble over {int(summary['n_scenarios'][0])} "
                 f"primitive scenarios\n(median + 10/90 envelope; never one tuned curve)")
    ax.legend(loc="best", fontsize=8); ax.grid(True, which="both", alpha=0.15)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path
