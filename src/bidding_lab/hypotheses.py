"""Every output of PREREGISTRATION 8 and 9 from the tables of one role (D075 to D078).

The statistics stages of the pipeline (D074) call one function each: `stats_h1` (H1 and the int8
change), `stats_h2`, `stats_h3` and `stats_pacing` (H4, H5 and the 96-slice run). Each takes arrays
the stage's child has read and checked, opens no file, and returns its part of the results file;
`hypotheses` joins the four parts and adds the agreement tables, which read labels of two
stages. `check_results` checks a results file for every key of D075.
"""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab import stats, utility
from bidding_lab.anchor import BETA, CAMPAIGN_PURPOSE, REPLICATES, SEED
from bidding_lab.counts import SECONDS_PER_DAY
from bidding_lab.utility import row_order_sum

LR, PROD, ESMM = "lr", "prod", "esmm"
MODELS = (LR, PROD, ESMM)
NONE, PID, DUAL = "none", "pid", "dual"
PACERS = (NONE, PID, DUAL)
R_VALUES = (0.25, 0.5)
SLICES = (24, 96)
BETAS = ("1000", "inf")
SEEDS = range(5)
NOT_COMPUTED = "not computed"
NOT_FINITE = "not finite"
INFINITY, MINUS_INFINITY, UNDEFINED = "infinity", "-infinity", "undefined"
ESMM_PAPER_GAIN = 0.0325  # ESMM over BASE, CTCVR AUC (ESMM paper, Table 2; PREREGISTRATION 8)
FORMAT = "bidding-lab results 1"
DRY_RUN_LABELS = "dry run, no label (PREREGISTRATION 4)"
UPPER = {LR: "LR", PROD: "PROD", ESMM: "ESMM"}
# Model pairs of F1, F2 and F4 and their agreement tables (PREREGISTRATION 8).
PAIRS = ((ESMM, PROD), (ESMM, LR), (PROD, LR))
# Pacer pairs of F3.
PACER_PAIRS = ((PID, NONE), (DUAL, NONE), (DUAL, PID))
# H1 and H3 (PREREGISTRATION 8); H5 against H3 at beta = infinity reads them as D078 renames them.
AGREEMENT = ("agree", "AUC only", "utility only", "opposite", "neither")
BUDGET_AGREEMENT = ("agree", "unbudgeted only", "budgeted only", "opposite", "neither")
H2_LABELS = ("above observed", "below observed", "not distinguishable")
LABELS = ("higher", "lower", "within 3%", "undecided")

IntArray = npt.NDArray[np.int64]
Int8Array = npt.NDArray[np.int8]
UInt8Array = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
# Score columns by graph file, then output, as D075 keys them: a scores table's columns.
ScoreKey = tuple[str, str]
Scores = Mapping[str, Mapping[str, Float32Array]]
# A replay table of the stage `replay` by model, seed (None for LR), r, pacer and slices.
ReplayKey = tuple[str, int | None, float, str, int]


class ResultsRefused(ValueError):
    """A results file without a key of D075, with a key D075 does not name, or a value of the
    wrong kind."""


# Inputs (D075).


@dataclass(frozen=True)
class Rows:
    """The rows table's `timestamp`, `campaign`, `cost`, `cpo` and `y` (D057) and the labels
    table's `click` and `ua_weight` (D073), rows in table order."""

    timestamp: IntArray
    campaign: IntArray
    cost: FloatArray
    cpo: FloatArray
    y: Int8Array
    click: Int8Array
    ua_weight: FloatArray

    def __post_init__(self) -> None:
        n = self.timestamp.shape[0]
        kinds = {
            "timestamp": np.int64,
            "campaign": np.int64,
            "cost": np.float64,
            "cpo": np.float64,
            "y": np.int8,
            "click": np.int8,
            "ua_weight": np.float64,
        }
        for name, dtype in kinds.items():
            column = getattr(self, name)
            if column.dtype != dtype or column.shape != (n,):
                raise ValueError(
                    f"rows: {name} is {column.dtype} {column.shape}; expected {dtype.__name__} "
                    f"({n},)"
                )


@dataclass(frozen=True)
class Graphs:
    """The frozen graphs by their configuration indices (`records/selection.json`): LR's trial,
    CTR-DeepFM's and CVR-DeepFM's of PROD, ESMM's."""

    lr: int
    ctr: int
    cvr: int
    esmm: int

    @classmethod
    def from_selection(cls, selection: Mapping[str, Any]) -> Graphs:
        return cls(
            lr=selection[LR]["index"],
            ctr=selection[PROD]["ctr_index"],
            cvr=selection[PROD]["cvr_index"],
            esmm=selection[ESMM]["index"],
        )

    def file(self, kind: str, seed: int | None, int8: bool = False) -> str:
        """`kind` is `lr`, `ctr-deepfm`, `cvr-deepfm` or `esmm` (D055's file names)."""
        suffix = ".int8.onnx" if int8 else ".onnx"
        if kind == LR:
            return f"trial-lr-{self.lr}{suffix}"
        index = {"ctr-deepfm": self.ctr, "cvr-deepfm": self.cvr, ESMM: self.esmm}[kind]
        return f"final-{kind}-{index}-seed{seed}{suffix}"


@dataclass(frozen=True)
class Replay:
    """A replay table (D057): one entry per campaign-day in scope in (day, campaign) order, and
    its meta's `totals`."""

    day: IntArray
    campaign: IntArray
    budget: FloatArray
    utility: FloatArray
    value: FloatArray
    spend: FloatArray
    tau: FloatArray
    binding: UInt8Array
    totals: Mapping[str, Any]


def score_keys(stage: str, graphs: Graphs) -> list[ScoreKey]:
    """The score columns a statistics stage reads, Python's scores of record (D075, D077, D078):
    `stats-h1` every float32 and int8 output that H1 and the int8 change use, `stats-h2` ESMM's
    `pcvr` and `pctr` and CTR-DeepFM's and CVR-DeepFM's `p`, `stats-h3` the outputs that bid.
    `stats-h3` reads the same keys of Go's scores when they differ from Python's (D078)."""
    bids = [(graphs.file(LR, None), "p")]
    for s in SEEDS:
        bids += [(graphs.file("ctr-deepfm", s), "p"), (graphs.file("cvr-deepfm", s), "p")]
        bids += [(graphs.file(ESMM, s), "pctcvr")]
    if stage == "stats-h3":
        return bids
    if stage == "stats-h2":
        return [
            (graphs.file(ESMM, 0), "pcvr"),
            (graphs.file(ESMM, 0), "pctr"),
            (graphs.file("ctr-deepfm", 0), "p"),
            (graphs.file("cvr-deepfm", 0), "p"),
        ]
    if stage == "stats-h1":
        h1 = bids + [(graphs.file(ESMM, 0), "pctr"), (graphs.file(ESMM, 0), "pcvr")]
        int8 = [(graphs.file(LR, None, int8=True), "p")]
        for s in SEEDS:
            int8 += [
                (graphs.file("ctr-deepfm", s, int8=True), "p"),
                (graphs.file("cvr-deepfm", s, int8=True), "p"),
                (graphs.file(ESMM, s, int8=True), "pctcvr"),
            ]
        return h1 + int8
    raise ValueError(f"{stage!r}: not a statistics stage reading scores")


def replay_keys() -> list[ReplayKey]:
    """The 132 replays of the stage `replay` (D074): LR's one fit and PROD's and ESMM's seeds 0 to
    4, each pacer, `r` and number of slices."""
    keys: list[ReplayKey] = []
    for model in MODELS:
        for seed in [None] if model == LR else list(SEEDS):
            for r in R_VALUES:
                for pacer in PACERS:
                    for slices in SLICES:
                        keys.append((model, seed, r, pacer, slices))
    return keys


# The contrasts of each family and reported item, in the order the results file lists them.


@dataclass(frozen=True)
class Spec:
    """A contrast's identity in the results file (D075) and whether the seed rule applies to it."""

    name: str
    first: str
    second: str
    seeded: bool
    model: str | None = None
    r: float | None = None
    pacer: str | None = None
    beta: str | None = None
    slices: int | None = None
    statistic: str | None = None

    def identity(self) -> dict[str, Any]:
        found: dict[str, Any] = {"name": self.name, "first": self.first, "second": self.second}
        for key in ("model", "r", "pacer", "beta", "slices"):
            if getattr(self, key) is not None:
                found[key] = getattr(self, key)
        return found


def auc_specs() -> list[Spec]:
    """F1 and H1's log loss contrasts."""
    return [Spec(f"{UPPER[a]} - {UPPER[b]}", a, b, True) for a, b in PAIRS]


def utility_specs(
    beta: str | None = None, r: float | None = None, pacer: str | None = None, slices: int = 24
) -> list[Spec]:
    """F2 and H3's other contrasts by `beta`; F4 and H5's `pid` contrasts by `r` and `pacer`."""
    return [
        Spec(
            f"{UPPER[a]} over {UPPER[b]}",
            a,
            b,
            True,
            r=r,
            pacer=pacer,
            beta=beta,
            slices=None if beta is not None else slices,
        )
        for a, b in PAIRS
    ]


def pacer_specs(slices: int = 24) -> list[Spec]:
    """F3: per model and `r`, the three pacer contrasts; LR's involve no network (D078)."""
    return [
        Spec(f"{a} over {b}", a, b, model != LR, model=model, r=r, slices=slices)
        for model in MODELS
        for r in R_VALUES
        for a, b in PACER_PAIRS
    ]


def esmm_pub_spec() -> Spec:
    return Spec("ESMM-pub - PROD", "esmm_pub", PROD, False)


def int8_spec(model: str, statistic: str) -> Spec:
    return Spec("int8 - float32", "int8", "float32", model != LR, model=model, statistic=statistic)


def slices_96_specs() -> list[Spec]:
    """F3's and F4's contrasts at 96 slices, reported without labels (D078)."""
    return pacer_specs(96) + [
        s for r in R_VALUES for s in utility_specs(r=r, pacer=DUAL, slices=96)
    ]


# The draw of the main bootstrap (D076) and the replicate loop.

ROWS, CLICKED, CAMPAIGN_DAYS = "rows", "clicked rows", "campaign-days"
Weighted = Callable[[FloatArray], float]


class Draws:
    """Replicate `q`'s one draw over the K campaigns, in sorted order, of all rows of the role:
    `default_rng([20261203, 7, q]).integers(0, K, K)`, D044's call (D076). Every set of rows or
    campaign-days takes its campaigns' counts from it."""

    def __init__(self, campaign: IntArray) -> None:
        self.campaigns, self.index = np.unique(campaign, return_inverse=True)

    def counts(self, q: int) -> FloatArray:
        k = self.campaigns.size
        draws = np.random.default_rng([SEED, CAMPAIGN_PURPOSE, q]).integers(0, k, k)
        counts: FloatArray = np.bincount(draws, minlength=k).astype(np.float64)
        return counts

    def positions(self, campaign: IntArray) -> IntArray:
        """Each campaign's position among the drawn campaigns; every campaign of a set is among
        those of all rows (D076)."""
        at = np.searchsorted(self.campaigns, campaign)
        found = at < self.campaigns.size
        found[found] = self.campaigns[at[found]] == campaign[found]
        if not found.all():
            raise ValueError(f"campaigns {np.unique(campaign[~found])[:5]} have no rows")
        positions: IntArray = at
        return positions


def draws_of(rows: Rows) -> Draws:
    """D076: the draw is over the campaigns of the rows of the role, the rows every stage takes."""
    return Draws(rows.campaign)


@dataclass(frozen=True)
class Statistic:
    """A statistic as a function of the weights of one set (D076): `ROWS`, `CLICKED` or
    `CAMPAIGN_DAYS`."""

    sample: str
    weighted: Weighted


Values = tuple[float, FloatArray]


def evaluate(
    draws: Draws,
    samples: Mapping[str, IntArray],
    statistics: Mapping[Any, Statistic],
    replicates: int,
) -> dict[Any, Values]:
    """Each statistic's point value, every weight 1 (D045), and its values in replicates 0 to
    `replicates - 1`, every statistic of one replicate weighted by that replicate's draw, so the
    contrasts formed from them are paired (METHODS 12). `samples` gives each set's position of
    every member among the drawn campaigns."""
    keys = list(statistics)
    used = sorted({statistics[k].sample for k in keys})
    points = {k: statistics[k].weighted(np.ones(samples[statistics[k].sample].size)) for k in keys}
    values = np.empty((replicates, len(keys)))
    for q in range(replicates):
        counts = draws.counts(q)
        weights = {s: counts[samples[s]] for s in used}
        for j, k in enumerate(keys):
            values[q, j] = statistics[k].weighted(weights[statistics[k].sample])
    return {k: (points[k], values[:, j].copy()) for j, k in enumerate(keys)}


def total_function(values: FloatArray) -> Weighted:
    """`sum w_i x_i` in row order: a utility over rows (D076 (a)) or a budgeted utility over the
    campaign-days in (day, campaign) order (D076 (c), D051's order)."""

    def weighted(w: FloatArray) -> float:
        return row_order_sum(w * values)

    return weighted


def level(values: Values) -> dict[str, Any]:
    """A reported level or ratio: point value and 95% interval (D040, D076)."""
    return {"value": values[0], "interval_95": list(stats.percentile_interval(values[1]))}


# A log loss is infinite on a row whose score is 0 with label 1, or 1 with label 0 (D032); such a
# level or contrast is recorded as it is, not dropped (D084).


def recorded(x: float) -> float | str:
    """A number as the results file holds it: finite, or "infinity", "-infinity", "undefined"."""
    if math.isfinite(x):
        return x
    if math.isnan(x):
        return UNDEFINED
    return INFINITY if x > 0 else MINUS_INFINITY


def all_finite(value: float, replicates: FloatArray) -> bool:
    return math.isfinite(value) and bool(np.isfinite(replicates).all())


def loss_interval(replicates: FloatArray) -> list[float | str] | str:
    """D040's positions over replicate values that may be infinite, an infinite end written as a
    word; "not finite" when a value is undefined (D084)."""
    if np.isnan(replicates).any():
        return NOT_FINITE
    return [recorded(x) for x in stats.percentile_interval(replicates, infinite=True)]


def loss_level(values: Values) -> dict[str, Any]:
    """A log loss level: `level`, or with a non-finite point value or replicate, the point value
    as recorded and the interval of `loss_interval` (D084)."""
    if all_finite(*values):
        return level(values)
    return {"value": recorded(values[0]), "interval_95": loss_interval(values[1])}


def loss_reported(
    specs: Sequence[Spec],
    contrasts: Sequence[stats.Contrast | None],
    seeds: Sequence[Sequence[float] | None] | None = None,
) -> list[dict[str, Any]]:
    """Log loss contrasts: `reported`, or with a non-finite point value or replicate, the point
    value as recorded, the interval of `loss_interval`, the p-value of METHODS 12 ("not finite"
    when a replicate value is undefined) and the MDD "not finite" (D084). Seed values are recorded
    the same way."""
    out = []
    for j, (spec, c) in enumerate(zip(specs, contrasts, strict=True)):
        s = None if seeds is None else seeds[j]
        if c is None or all_finite(c.value, c.replicates):
            (record,) = reported([spec], [c], None if seeds is None else [s])
        else:
            defined = not np.isnan(c.replicates).any()
            record = spec.identity() | {
                "value": recorded(c.value),
                "relative": False,
                "interval_95": loss_interval(c.replicates),
                "p": stats.p_value(c.replicates, infinite=True) if defined else NOT_FINITE,
                "mdd": NOT_FINITE,
                "seed_rule": None,
                "label": None,
                "seeds": None,
            }
        if s is not None and record["seeds"] != NOT_COMPUTED:
            record["seeds"] = [recorded(x) for x in s]
        out.append(record)
    return out


# Scores (D051, D075, D077).


def column(scores: Scores, file: str, output: str, n: int) -> Float32Array:
    try:
        found = scores[file][output]
    except KeyError:
        raise ValueError(f"no scores of {file} {output}") from None
    if found.dtype != np.float32 or found.shape != (n,):
        raise ValueError(f"{file} {output}: {found.dtype} {found.shape}; expected float32 ({n},)")
    return found


def model_score(
    scores: Scores, graphs: Graphs, model: str, seed: int, n: int, int8: bool = False
) -> Float32Array:
    """The float32 score a model ranks and bids with at `seed` (D051, D075): LR's `p` (its one
    fit), ESMM's `pctcvr`, PROD's float32 product of CTR-DeepFM's and CVR-DeepFM's `p` at the
    same seed. With `int8`, the int8 graphs' scores, so int8 PROD is the product of the two int8
    scores (D077)."""
    if model == LR:
        return column(scores, graphs.file(LR, None, int8), "p", n)
    if model == ESMM:
        return column(scores, graphs.file(ESMM, seed, int8), "pctcvr", n)
    ctr = column(scores, graphs.file("ctr-deepfm", seed, int8), "p", n)
    cvr = column(scores, graphs.file("cvr-deepfm", seed, int8), "p", n)
    product: Float32Array = np.multiply(ctr, cvr, dtype=np.float32)
    return product


def computed_models(not_computed: Collection[str]) -> list[str]:
    unknown = set(not_computed) - set(MODELS)
    if unknown:
        raise ValueError(f"not computed: {sorted(unknown)} are not models {MODELS}")
    return [m for m in MODELS if m not in not_computed]


# Contrasts and their records (D041, D075, D081).


def contrast_value(first: float, second: float) -> float:
    """A utility contrast at one seed, in the form PREREGISTRATION 5 gives that seed's
    `U(second)` (D081): relative when it is positive, otherwise absolute; `stats.utility_contrast`
    forms the point value the same way."""
    return first / second - 1 if second > 0 else first - second


def not_computed_record(spec: Spec, holm: bool) -> dict[str, Any]:
    """A contrast S8 leaves not computed: its identity and every statistic "not computed"
    (D074, D075)."""
    keys = ["value", "relative", "interval_95", "p", "p_holm", "mdd", "seed_rule", "label"]
    return spec.identity() | {k: NOT_COMPUTED for k in [*keys, "seeds"] if holm or k != "p_holm"}


def labelled(
    specs: Sequence[Spec],
    contrasts: Sequence[stats.Contrast | None],
    seeds: Sequence[Sequence[float]],
    holm_adjusted: bool = True,
) -> list[dict[str, Any]]:
    """A family of PREREGISTRATION 9, Holm-adjusted, or H3's contrasts at beta = infinity,
    labelled by unadjusted p (PREREGISTRATION 8): `stats.family` over the contrasts computed, a
    contrast S8 leaves not computed counting in Holm's procedure with p = 1 (D081). The seed
    values enter where the seed rule applies (`Spec.seeded`)."""
    present = [j for j, c in enumerate(contrasts) if c is not None]
    records = iter(
        stats.family(
            [c for c in contrasts if c is not None],
            [list(seeds[j]) if specs[j].seeded else None for j in present],
            holm_adjusted,
            size=len(contrasts),
        )
    )
    out = []
    for spec, c, s in zip(specs, contrasts, seeds, strict=True):
        if c is None:
            out.append(not_computed_record(spec, holm_adjusted))
            continue
        out.append(spec.identity() | next(records) | {"seeds": list(s) if spec.seeded else None})
    return out


def reported(
    specs: Sequence[Spec],
    contrasts: Sequence[stats.Contrast | None],
    seeds: Sequence[Sequence[float] | None] | None = None,
) -> list[dict[str, Any]]:
    """Reported contrasts, no rule (D075, D076): point value, 95% interval, unadjusted p, MDD and,
    for a relative utility contrast, the 90% interval and the band; no label, no seed rule."""
    found = []
    for j, (spec, c) in enumerate(zip(specs, contrasts, strict=True)):
        if c is None:
            found.append(not_computed_record(spec, holm=False))
            continue
        (record,) = stats.family([c], [None], holm_adjusted=False)
        s = None if seeds is None else seeds[j]
        found.append(
            spec.identity()
            | record
            | {"seed_rule": None, "label": None, "seeds": None if s is None else list(s)}
        )
    return found


Family = tuple[list[Spec], list[stats.Contrast | None], list[list[float]]]


def holm_families(families: Sequence[Family]) -> list[list[dict[str, Any]]]:
    """Each family adjusted on its own: the families are not combined (PREREGISTRATION 9)."""
    return [labelled(specs, contrasts, seeds) for specs, contrasts, seeds in families]


# H1 and the int8 change (D077).


def stats_h1(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
    int8_not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h1": ..., "int8": ...}` (D077) from Python's raw scores of record. `not_computed` names
    the models S8 leaves without Python float32 scores, `int8_not_computed` those without int8
    scores (D074); their items are "not computed"."""
    computed = computed_models(not_computed)
    int8_computed = [m for m in computed_models(int8_not_computed) if m in computed]
    n = rows.y.size
    y, click = rows.y, rows.click
    clicked = np.flatnonzero(click == 1)
    draws = draws_of(rows)
    samples = {ROWS: draws.index, CLICKED: draws.index[clicked]}

    def score(model: str, seed: int, int8: bool = False) -> Float32Array:
        return model_score(scores, graphs, model, seed, n, int8)

    p = {m: score(m, 0) for m in computed}
    statistics: dict[Any, Statistic] = {}
    for m in computed:
        statistics["auc", m] = Statistic(ROWS, stats.auc_function(y, p[m]))
        statistics["log_loss", m] = Statistic(ROWS, stats.log_loss_function(y, p[m]))
        statistics["mean_ratio", m] = Statistic(ROWS, stats.mean_ratio_function(y, p[m]))
    esmm0, ctr0 = graphs.file(ESMM, 0), graphs.file("ctr-deepfm", 0)
    if ESMM in computed:
        pctr, pcvr = column(scores, esmm0, "pctr", n), column(scores, esmm0, "pcvr", n)
        statistics["ctr_auc", ESMM] = Statistic(ROWS, stats.auc_function(click, pctr))
        statistics["cvr_auc", ESMM] = Statistic(
            CLICKED, stats.auc_function(y[clicked], pcvr[clicked])
        )
    if PROD in computed:
        ctr_p = column(scores, ctr0, "p", n)
        cvr_p = column(scores, graphs.file("cvr-deepfm", 0), "p", n)
        statistics["ctr_auc", "ctr_deepfm"] = Statistic(ROWS, stats.auc_function(click, ctr_p))
        statistics["cvr_auc", "cvr_deepfm"] = Statistic(
            CLICKED, stats.auc_function(y[clicked], cvr_p[clicked])
        )
    if ESMM in computed and PROD in computed:
        pub = np.multiply(
            column(scores, esmm0, "pcvr", n), column(scores, ctr0, "p", n), dtype=np.float32
        )
        statistics["auc", "esmm_pub"] = Statistic(ROWS, stats.auc_function(y, pub))
    values = evaluate(draws, samples, statistics, replicates)
    del statistics

    # Seeds 1 to 4: point values only (D076). LR has one fit, its value at every seed.
    at_seed: dict[tuple[str, str, int], float] = {}
    for m in computed:
        for s in SEEDS:
            if s == 0 or m == LR:
                at_seed["auc", m, s] = values["auc", m][0]
                at_seed["log_loss", m, s] = values["log_loss", m][0]
            else:
                ps = score(m, s)
                at_seed["auc", m, s] = stats.auc(y, ps)
                at_seed["log_loss", m, s] = stats.log_loss(y, ps)

    def pair_contrasts(statistic: str) -> tuple[list[stats.Contrast | None], list[list[float]]]:
        contrasts: list[stats.Contrast | None] = []
        seeds: list[list[float]] = []
        for a, b in PAIRS:
            if a not in computed or b not in computed:
                contrasts.append(None)
                seeds.append([])
                continue
            (va, ra), (vb, rb) = values[statistic, a], values[statistic, b]
            contrasts.append(stats.difference(va, vb, ra, rb))
            seeds.append([at_seed[statistic, a, s] - at_seed[statistic, b, s] for s in SEEDS])
        return contrasts, seeds

    def levels(key: tuple[str, str]) -> Any:
        return level(values[key]) if key in values else NOT_COMPUTED

    auc_contrasts, auc_seeds = pair_contrasts("auc")
    log_loss_contrasts, _ = pair_contrasts("log_loss")
    pub_contrast = None
    if ("auc", "esmm_pub") in values:
        (v_pub, r_pub), (v_prod, r_prod) = values["auc", "esmm_pub"], values["auc", PROD]
        pub_contrast = stats.difference(v_pub, v_prod, r_pub, r_prod)
    h1 = {
        "family": labelled(auc_specs(), auc_contrasts, auc_seeds),
        "models": {
            m: (
                {
                    "auc": level(values["auc", m]),
                    "log_loss": loss_level(values["log_loss", m]),
                    "mean_ratio": level(values["mean_ratio", m]),
                    "ece": stats.ece(y, p[m]),
                }
                if m in computed
                else dict.fromkeys(("auc", "log_loss", "mean_ratio", "ece"), NOT_COMPUTED)
            )
            for m in MODELS
        },
        "log_loss_contrasts": loss_reported(auc_specs(), log_loss_contrasts),
        "ctr_auc": {k: levels(("ctr_auc", k)) for k in (ESMM, "ctr_deepfm")},
        "cvr_auc": {k: levels(("cvr_auc", k)) for k in (ESMM, "cvr_deepfm")},
        "esmm_pub": {
            "auc": levels(("auc", "esmm_pub")),
            "contrast": reported([esmm_pub_spec()], [pub_contrast])[0],
            "paper_gain": ESMM_PAPER_GAIN,
        },
        "per_day": auc_per_day(rows, p),
    }
    return {
        "h1": h1,
        "int8": int8_change(
            rows, scores, graphs, values, at_seed, int8_computed, draws, samples, replicates
        ),
    }


def auc_per_day(rows: Rows, p: Mapping[str, Float32Array]) -> list[dict[str, Any]]:
    """Each day's AUC of every model and the three F1 contrasts, point values (D076, D077)."""
    day = rows.timestamp // SECONDS_PER_DAY
    out = []
    for d in np.unique(day).tolist():
        mask = day == d
        auc = {m: stats.auc(rows.y[mask], p[m][mask]) for m in p}
        contrasts = {
            spec.name: auc[a] - auc[b] if a in auc and b in auc else NOT_COMPUTED
            for spec, (a, b) in zip(auc_specs(), PAIRS, strict=True)
        }
        levels = {m: auc.get(m, NOT_COMPUTED) for m in MODELS}
        out.append({"day": d, "auc": levels, "contrasts": contrasts})
    return out


def int8_change(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    float32: Mapping[Any, Values],
    float32_at_seed: Mapping[tuple[str, str, int], float],
    computed: Sequence[str],
    draws: Draws,
    samples: Mapping[str, IntArray],
    replicates: int,
) -> dict[str, Any]:
    """The int8 graph's AUC and log loss minus the float32 graph's, per model, seed 0 with
    intervals, seeds 1 to 4 as point values, no rule (D077); paired with the float32 replicates
    by the same draws."""
    n, y = rows.y.size, rows.y
    statistics: dict[Any, Statistic] = {}
    for m in computed:
        p8 = model_score(scores, graphs, m, 0, n, int8=True)
        statistics["auc", m] = Statistic(ROWS, stats.auc_function(y, p8))
        statistics["log_loss", m] = Statistic(ROWS, stats.log_loss_function(y, p8))
    values = evaluate(draws, samples, statistics, replicates)
    del statistics
    found: dict[str, Any] = {}
    for m in MODELS:
        found[m] = {}
        for statistic in ("auc", "log_loss"):
            spec = int8_spec(m, statistic)
            if m not in computed:
                found[m][statistic] = not_computed_record(spec, holm=False)
                continue
            (v8, r8), (v32, r32) = values[statistic, m], float32[statistic, m]
            seeds = None
            if m != LR:
                seeds = [v8 - v32]
                for s in list(SEEDS)[1:]:
                    p8 = model_score(scores, graphs, m, s, n, int8=True)
                    at = stats.auc(y, p8) if statistic == "auc" else stats.log_loss(y, p8)
                    seeds.append(at - float32_at_seed[statistic, m, s])
            report = loss_reported if statistic == "log_loss" else reported
            (found[m][statistic],) = report([spec], [stats.difference(v8, v32, r8, r32)], [seeds])
    return found


# H2 (D077).


def cvr_ratio_function(y: Int8Array, click: Int8Array, pcvr: Float32Array) -> Weighted:
    """`R = (sum w pcvr / sum w) / (sum w y / sum w click)`, each sum in row order; every weight
    1 gives `(sum pcvr / n) / (sum y / sum click)` (METHODS 7, D077)."""
    p, yy, c = pcvr.astype(np.float64), y.astype(np.float64), click.astype(np.float64)

    def weighted(w: FloatArray) -> float:
        mean = row_order_sum(w * p) / row_order_sum(w)
        return mean / (row_order_sum(w * yy) / row_order_sum(w * c))

    return weighted


def h2_label(interval: Sequence[float]) -> str:
    """PREREGISTRATION 8: above when the 95% interval's lower end exceeds 1, below when its upper
    end is below 1."""
    if interval[0] > 1:
        return H2_LABELS[0]
    if interval[1] < 1:
        return H2_LABELS[1]
    return H2_LABELS[2]


def stats_h2(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h2": ...}` (D077) from Python's raw scores of record at seed 0, with
    `validation_ratio` null; `hypotheses` sets it."""
    computed = computed_models(not_computed)
    n = rows.y.size
    draws = draws_of(rows)
    statistics: dict[Any, Statistic] = {}
    if ESMM in computed:
        esmm0 = graphs.file(ESMM, 0)
        pcvr = column(scores, esmm0, "pcvr", n)
        statistics["ratio"] = Statistic(ROWS, cvr_ratio_function(rows.y, rows.click, pcvr))
        pctr = column(scores, esmm0, "pctr", n)
        statistics["pctr", ESMM] = Statistic(ROWS, stats.mean_ratio_function(rows.click, pctr))
    if PROD in computed:
        cvr = column(scores, graphs.file("cvr-deepfm", 0), "p", n)
        statistics["cvr_deepfm"] = Statistic(ROWS, cvr_ratio_function(rows.y, rows.click, cvr))
        ctr = column(scores, graphs.file("ctr-deepfm", 0), "p", n)
        statistics["pctr", "ctr_deepfm"] = Statistic(
            ROWS, stats.mean_ratio_function(rows.click, ctr)
        )
    values = evaluate(draws, {ROWS: draws.index}, statistics, replicates)
    ratio: Any = NOT_COMPUTED
    if "ratio" in values:
        ratio = level(values["ratio"])
        ratio["label"] = h2_label(ratio["interval_95"])
    h2 = {
        "ratio": ratio,
        "cvr_deepfm_ratio": level(values["cvr_deepfm"]) if "cvr_deepfm" in values else NOT_COMPUTED,
        "pctr_mean_ratios": {
            k: level(values["pctr", k]) if ("pctr", k) in values else NOT_COMPUTED
            for k in (ESMM, "ctr_deepfm")
        },
        "validation_ratio": None,
    }
    return {"h2": h2}


# H3 (D078).


def day_means(p: FloatArray, day: IntArray, days: int) -> FloatArray:
    """`m_d`: the row-order sum of the scores of every row of day `d`, every campaign included,
    divided by their number (D051)."""
    means = np.empty(days)
    for d in range(days):
        of_day = p[day == d]
        means[d] = row_order_sum(of_day) / of_day.size
    return means


def calibrated(p: Float32Array, day: IntArray, days: int, y_bar: float) -> FloatArray:
    """`p_cal = (p * ȳ) / m_d` in float64, element by element, the bits of D051's loop (D078).
    `day` is each row's position among the `days` days of the rows."""
    q = p.astype(np.float64)
    cal: FloatArray = (q * y_bar) / day_means(q, day, days)[day]
    return cal


def row_utilities(beta: str, a: FloatArray, rows: Rows, p: FloatArray) -> FloatArray:
    """Per-row utilities of the bids `v p` at beta = 1000 or infinity (METHODS 8)."""
    if beta == "inf":
        return utility.empirical_utility(a, rows.cpo, rows.cost, p)
    return utility.expected_utility(a, rows.cpo, rows.cost, p, BETA)


def utilities(a: FloatArray, rows: Rows, p: FloatArray) -> dict[str, FloatArray]:
    return {beta: row_utilities(beta, a, rows, p) for beta in BETAS}


def stats_h3(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    y_bar: float,
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
    go_scores: Scores | None = None,
    go_not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h3": ...}` (D078) without the agreement tables, which `hypotheses` adds. Calibrated bids
    use each seed's own day means; raw bids `v p`; `U_A` takes `a = ua_weight`. `go_scores`, given
    only when Go's scores of record differ from Python's (D056), adds `go_scores.beta_inf`."""
    computed = computed_models(not_computed)
    n = rows.y.size
    a_lc = rows.y.astype(np.float64)
    days, day = np.unique(rows.timestamp // SECONDS_PER_DAY, return_inverse=True)
    draws = draws_of(rows)

    def cal(source: Scores, m: str, s: int) -> FloatArray:
        return calibrated(model_score(source, graphs, m, s, n), day, days.size, y_bar)

    statistics: dict[Any, Statistic] = {}
    per_row: dict[str, FloatArray] = {}
    win_rates: dict[str, Any] = dict.fromkeys(MODELS, NOT_COMPUTED)
    for m in computed:
        p_cal = cal(scores, m, 0)
        win_rates[m] = int(np.count_nonzero(utility.won(p_cal, rows.cpo, rows.cost))) / n
        raw = model_score(scores, graphs, m, 0, n).astype(np.float64)
        sets = {
            "u_lc": utilities(a_lc, rows, p_cal),
            "raw": utilities(a_lc, rows, raw),
            "u_a": utilities(rows.ua_weight, rows, p_cal),
        }
        per_row[m] = sets["u_lc"]["1000"]
        for kind, per_beta in sets.items():
            for beta, u in per_beta.items():
                statistics[kind, m, beta] = Statistic(ROWS, total_function(u))
    go_computed = computed_models(go_not_computed) if go_scores is not None else []
    for m in go_computed:
        assert go_scores is not None
        u = utility.empirical_utility(a_lc, rows.cpo, rows.cost, cal(go_scores, m, 0))
        statistics["go", m, "inf"] = Statistic(ROWS, total_function(u))
    values = evaluate(draws, {ROWS: draws.index}, statistics, replicates)
    del statistics

    def at_seeds(source: Scores, m: str, beta: str, kind: str) -> list[float]:
        """`U_LC` with calibrated bids at seeds 0 to 4; LR's one fit at every seed."""
        found = [values[kind, m, beta][0]]
        for s in list(SEEDS)[1:]:
            if m == LR:
                found.append(found[0])
                continue
            found.append(row_order_sum(row_utilities(beta, a_lc, rows, cal(source, m, s))))
        return found

    def contrasts(
        kind: str, beta: str, models: Sequence[str], source: Scores | None = None
    ) -> tuple[list[stats.Contrast | None], list[list[float]]]:
        found: list[stats.Contrast | None] = []
        seeds: list[list[float]] = []
        u_seeds = {m: at_seeds(source, m, beta, kind) for m in models} if source else {}
        for first, second in PAIRS:
            if first not in models or second not in models:
                found.append(None)
                seeds.append([])
                continue
            (v1, r1), (v2, r2) = values[kind, first, beta], values[kind, second, beta]
            found.append(stats.utility_contrast(v1, v2, r1, r2))
            pairs = zip(u_seeds.get(first, []), u_seeds.get(second, []), strict=True)
            seeds.append([contrast_value(u1, u2) for u1, u2 in pairs])
        return found, seeds

    def by_beta(kind: str) -> dict[str, Any]:
        return {
            beta: {
                "utilities": {
                    m: level(values[kind, m, beta]) if m in computed else NOT_COMPUTED
                    for m in MODELS
                },
                "contrasts": reported(utility_specs(beta), contrasts(kind, beta, computed)[0]),
            }
            for beta in BETAS
        }

    f2, f2_seeds = contrasts("u_lc", "1000", computed, scores)
    inf, inf_seeds = contrasts("u_lc", "inf", computed, scores)
    h3: dict[str, Any] = {
        "family": labelled(utility_specs("1000"), f2, f2_seeds),
        "beta_inf": labelled(utility_specs("inf"), inf, inf_seeds, holm_adjusted=False),
        "utilities": {
            m: {b: level(values["u_lc", m, b]) for b in BETAS}
            if m in computed
            else dict.fromkeys(BETAS, NOT_COMPUTED)
            for m in MODELS
        },
        "raw": by_beta("raw"),
        "u_a": by_beta("u_a"),
        "win_rates": win_rates,
        "per_day": utility_per_day(rows.timestamp, per_row),
    }
    if go_scores is not None:
        go, go_seeds = contrasts("go", "inf", go_computed, go_scores)
        h3["go_scores"] = {
            "beta_inf": labelled(utility_specs("inf"), go, go_seeds, holm_adjusted=False)
        }
    return {"h3": h3}


def utility_per_day(timestamp: IntArray, per_row: Mapping[str, FloatArray]) -> list[dict[str, Any]]:
    """Each day's `U_LC` at beta = 1000 of every model, calibrated bids at seed 0, and the three
    F2 contrasts, each in the form its day's `U(second)` gives (D076, D078, D081)."""
    day = timestamp // SECONDS_PER_DAY
    out = []
    for d in np.unique(day).tolist():
        mask = day == d
        u = {m: row_order_sum(per_row[m][mask]) for m in per_row}
        contrasts = {
            spec.name: contrast_value(u[a], u[b]) if a in u and b in u else NOT_COMPUTED
            for spec, (a, b) in zip(utility_specs(), PAIRS, strict=True)
        }
        levels = {m: u.get(m, NOT_COMPUTED) for m in MODELS}
        out.append({"day": d, "utilities": levels, "contrasts": contrasts})
    return out


# H4 and H5 (D078).

H5_PACER = DUAL  # fixed before any result (PREREGISTRATION 8)
SPEND_RATIO = 0.95  # H4 reported: share of binding campaign-days with spend / B at least 0.95


def checked_replays(
    replays: Mapping[ReplayKey, Replay], computed: Sequence[str]
) -> tuple[list[ReplayKey], Replay]:
    """The replays of the computed models; every one lists the same campaign-days in scope, with
    the same budget at one `r` (scope and budget depend on the rows only, D051, D076), and the
    same binding at one model, seed and `r` (binding compares the unpaced bids with `B`, D078)."""
    keys = [k for k in replay_keys() if k[0] in computed]
    missing = [k for k in keys if k not in replays]
    if missing:
        raise ValueError(f"{len(missing)} replays missing, first {missing[0]}")
    if not keys:
        raise ValueError("no model with replays")
    first = replays[keys[0]]
    if first.day.size == 0:
        raise ValueError("no campaign-day in scope")
    budgets: dict[float, FloatArray] = {}
    binding: dict[tuple[str, int | None, float], UInt8Array] = {}
    for key in keys:
        replay = replays[key]
        model, seed, r, _, _ = key
        if not (
            np.array_equal(replay.day, first.day)
            and np.array_equal(replay.campaign, first.campaign)
        ):
            raise ValueError(f"replay {key}: other campaign-days in scope than {keys[0]}")
        budget = budgets.setdefault(r, replay.budget)
        if not np.array_equal(replay.budget, budget):
            raise ValueError(f"replay {key}: other budgets than another replay at r = {r}")
        bound = binding.setdefault((model, seed, r), replay.binding)
        if not np.array_equal(replay.binding, bound):
            raise ValueError(f"replay {key}: other binding campaign-days than another pacer")
        total = row_order_sum(replay.utility)
        if total != replay.totals["utility"]:
            raise ValueError(f"replay {key}: utility sums to {total}, its totals {replay.totals}")
    return keys, first


def pacer_item(key: ReplayKey, replay: Replay | None) -> dict[str, Any]:
    """H4's reported point values of one replay (D078)."""
    model, seed, r, pacer, slices = key
    item: dict[str, Any] = {"model": model, "seed": seed, "r": r, "pacer": pacer, "slices": slices}
    if replay is None:
        return item | dict.fromkeys(PACER_ITEMS[5:], NOT_COMPUTED)
    ratio = replay.spend / replay.budget
    binding = replay.binding == 1
    n_binding = int(np.count_nonzero(binding))
    at_least = int(np.count_nonzero(binding & (ratio >= SPEND_RATIO)))
    return item | {
        "campaign_days": int(replay.day.size),
        "binding": n_binding,
        "utility": row_order_sum(replay.utility),
        "value": row_order_sum(replay.value),
        "spend": row_order_sum(replay.spend),
        "median_spend_ratio": float(np.median(ratio)),
        "share_binding_spend_ratio_at_least_0_95": at_least / n_binding if n_binding else None,
        "mean_tau": row_order_sum(replay.tau) / replay.tau.size,
    }


def stats_pacing(
    rows: Rows,
    replays: Mapping[ReplayKey, Replay],
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h4": ..., "h5": ...}` (D078) without H5's agreement table, which `hypotheses` adds.
    Budgeted utility is a replay's total; a replicate's is the (day, campaign)-order sum of each
    campaign-day's utility times its campaign's draw count (D076). `not_computed` names the
    models S8 leaves without Go scores or replays (D074)."""
    computed = computed_models(not_computed)

    def run(model: str, seed: int, r: float, pacer: str, slices: int) -> ReplayKey:
        return (model, None if model == LR else seed, r, pacer, slices)

    # With every model left without replays (S8), every contrast and item is not computed.
    values: dict[Any, Values] = {}
    total: dict[ReplayKey, float] = {}
    if computed:
        keys, first = checked_replays(replays, computed)
        draws = draws_of(rows)
        samples = {CAMPAIGN_DAYS: draws.positions(first.campaign)}
        statistics = {
            k: Statistic(CAMPAIGN_DAYS, total_function(replays[k].utility))
            for k in keys
            if k[1] in (None, 0)
        }
        values = evaluate(draws, samples, statistics, replicates)
        total = {k: row_order_sum(replays[k].utility) for k in keys}

    def contrasts(
        specs: list[Spec], pairs: list[tuple[str, str, str, str, float]], slices: int
    ) -> Family:
        """Each pair `(first model, first pacer, second model, second pacer, r)`."""
        found: list[stats.Contrast | None] = []
        seeds: list[list[float]] = []
        for m1, p1, m2, p2, r in pairs:
            if m1 not in computed or m2 not in computed:
                found.append(None)
                seeds.append([])
                continue
            (v1, r1), (v2, r2) = (
                values[run(m1, 0, r, p1, slices)],
                values[run(m2, 0, r, p2, slices)],
            )
            found.append(stats.utility_contrast(v1, v2, r1, r2))
            seeds.append(
                [
                    contrast_value(
                        total[run(m1, s, r, p1, slices)], total[run(m2, s, r, p2, slices)]
                    )
                    for s in SEEDS
                ]
            )
        return specs, found, seeds

    def pacer_family(slices: int) -> Family:
        pairs = [(m, a, m, b, r) for m in MODELS for r in R_VALUES for a, b in PACER_PAIRS]
        return contrasts(pacer_specs(slices), pairs, slices)

    def model_family(pacer: str, slices: int) -> Family:
        specs = [sp for r in R_VALUES for sp in utility_specs(r=r, pacer=pacer, slices=slices)]
        pairs = [(a, pacer, b, pacer, r) for r in R_VALUES for a, b in PAIRS]
        return contrasts(specs, pairs, slices)

    f3, f4 = holm_families([pacer_family(24), model_family(H5_PACER, 24)])
    f3_96, f4_96 = pacer_family(96), model_family(H5_PACER, 96)
    pid_specs, pid_contrasts, _ = model_family(PID, 24)
    items = [
        pacer_item(
            run(m, 0, r, pacer, s), replays[run(m, 0, r, pacer, s)] if m in computed else None
        )
        for m in MODELS
        for r in R_VALUES
        for pacer in PACERS
        for s in SLICES
    ]
    h4 = {
        "family": f3,
        "pacers": items,
        "slices_96": reported(f3_96[0] + f4_96[0], f3_96[1] + f4_96[1]),
    }
    h5 = {"family": f4, "pid": reported(pid_specs, pid_contrasts)}
    return {"h4": h4, "h5": h5}


# The results file's hypotheses (D075, D078).

STAGES = ("stats-h1", "stats-h2", "stats-h3", "stats-pacing")


def agreement(first: str, second: str, categories: Sequence[str]) -> str:
    """Two labels of one pair (D078): both "higher" or both "lower"; the first only; the second
    only; one "higher", the other "lower"; neither. "within 3%" and "undecided" are neither
    "higher" nor "lower"; a contrast S8 leaves not computed leaves the agreement not computed."""
    if NOT_COMPUTED in (first, second):
        return NOT_COMPUTED
    directed = ("higher", "lower")
    a, b = first in directed, second in directed
    if a and b:
        return categories[0] if first == second else categories[3]
    if a:
        return categories[1]
    if b:
        return categories[2]
    return categories[4]


def hypotheses(
    parts: Mapping[str, Mapping[str, Any]], validation_ratio: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """`h1` to `h5` and `int8` of the results file from the four statistics stages' outputs, by
    stage name, with the agreement tables of H1 and H3 and of H3 and H5 (D078). In the main read
    `validation_ratio` is `{"value", "interval_95", "dry_run_sha256"}`: `R` of
    `records/dry-run.json` and that file's SHA-256 (D075); null in the dry run."""
    if sorted(parts) != sorted(STAGES):
        raise ValueError(f"stages {sorted(parts)}; expected {sorted(STAGES)}")
    h1, int8 = parts["stats-h1"]["h1"], parts["stats-h1"]["int8"]
    h2 = dict(parts["stats-h2"]["h2"]) | {"validation_ratio": validation_ratio}
    h3 = dict(parts["stats-h3"]["h3"])
    h4, h5 = parts["stats-pacing"]["h4"], dict(parts["stats-pacing"]["h5"])
    names = [spec.name for spec in utility_specs()]
    h3_agreement = {
        name: agreement(a["label"], b["label"], AGREEMENT)
        for name, a, b in zip(names, h1["family"], h3["family"], strict=True)
    }

    def with_h5(beta_inf: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
        found = {}
        for i, r in enumerate(R_VALUES):
            f4 = h5["family"][3 * i : 3 * i + 3]
            found[str(r)] = {
                name: agreement(a["label"], b["label"], BUDGET_AGREEMENT)
                for name, a, b in zip(names, beta_inf, f4, strict=True)
            }
        return found

    go = h3.pop("go_scores", None)
    h3["agreement"] = h3_agreement
    if go is not None:
        h3["go_scores"] = dict(go) | {"agreement": with_h5(go["beta_inf"])}
    h5["agreement"] = with_h5(h3["beta_inf"])
    found = {"h1": h1, "h2": h2, "h3": h3, "h4": h4, "h5": h5, "int8": int8}
    _check_h1(h1, "h1")
    _check_int8(int8, "int8")
    _check_h2(h2, "h2", dry_run=validation_ratio is None)
    _check_h3(h3, "h3")
    _check_h4(h4, "h4")
    _check_h5(h5, "h5")
    return found


# The results file (D075).


def check_results(record: Mapping[str, Any]) -> None:
    """Raises `ResultsRefused` unless `record` holds every key of D075 and no other, with the
    contrasts of every family and reported item in the order this module writes them."""
    dry_run = record.get("dry_run")
    top = [
        "format",
        "role",
        "dry_run",
        "read",
        "entry_commit",
        "manifest_sha256",
        "commit",
        "versions",
        "cpu",
        "rows",
        "conditions",
        "scores_comparison",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "int8",
        "stages",
        "inputs",
    ]
    _keys(record, "results", top + (["labels"] if dry_run is True else []))
    _equal(record["format"], FORMAT, "format")
    if not isinstance(dry_run, bool):
        raise ResultsRefused(f"dry_run: expected true or false, got {dry_run!r}")
    _equal(record["role"], "validation" if dry_run else "test", "role")
    if dry_run:
        _equal(record["labels"], DRY_RUN_LABELS, "labels")
    for key in ("read", "entry_commit", "manifest_sha256"):
        if (record[key] is None) != dry_run:
            raise ResultsRefused(f"{key}: null in the dry run only, got {record[key]!r}")
    for key in ("commit", "cpu"):
        _kind(record[key], str, key)
    for key in ("versions", "rows", "conditions", "inputs"):
        _kind(record[key], dict, key)
    _kind(record["stages"], list, "stages")
    _check_h1(record["h1"], "h1")
    _check_int8(record["int8"], "int8")
    _check_h2(record["h2"], "h2", dry_run)
    _check_h3(record["h3"], "h3")
    _check_h4(record["h4"], "h4")
    _check_h5(record["h5"], "h5")


def _kind(value: Any, kind: type, path: str) -> None:
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        raise ResultsRefused(f"{path}: expected {kind.__name__}, got {value!r}")


def _equal(value: Any, expected: Any, path: str) -> None:
    if value != expected:
        raise ResultsRefused(f"{path}: expected {expected!r}, got {value!r}")


def _keys(obj: Any, path: str, required: Sequence[str], optional: Sequence[str] = ()) -> None:
    _kind(obj, dict, path)
    missing = [k for k in required if k not in obj]
    extra = [k for k in obj if k not in required and k not in optional]
    if missing or extra:
        raise ResultsRefused(f"{path}: missing {missing}, not in D075 {extra}")


def _number(value: Any, path: str) -> None:
    if value in (NOT_COMPUTED, NOT_FINITE, INFINITY, MINUS_INFINITY, UNDEFINED):
        return
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ResultsRefused(f"{path}: expected a number or {NOT_COMPUTED!r}, got {value!r}")


def _interval(value: Any, path: str) -> None:
    if value == NOT_FINITE:
        return
    if not isinstance(value, list) or len(value) != 2:
        raise ResultsRefused(f"{path}: expected [low, high], got {value!r}")
    for i, end in enumerate(value):
        _number(end, f"{path}[{i}]")


def _level(value: Any, path: str, extra: Sequence[str] = ()) -> None:
    """`{"value", "interval_95"}` or "not computed"."""
    if value == NOT_COMPUTED:
        return
    _keys(value, path, ["value", "interval_95", *extra])
    _number(value["value"], f"{path}.value")
    _interval(value["interval_95"], f"{path}.interval_95")


def _list(value: Any, path: str, n: int) -> list[Any]:
    if not isinstance(value, list) or len(value) != n:
        raise ResultsRefused(f"{path}: expected a list of {n}, got {value!r}")
    return value


def _contrast(
    value: Any, path: str, spec: Spec, family: str | None, utility: bool, labelled: bool
) -> None:
    """A contrast (D075): its identity, then the keys `stats.family` writes. `family` is "holm"
    for a family's contrast, "unadjusted" for H3's at beta = infinity, None for a reported one."""
    identity = spec.identity()
    stats_keys = ["value", "relative", "interval_95", "p", "mdd", "seed_rule", "label", "seeds"]
    if family == "holm":
        stats_keys.insert(4, "p_holm")
    if isinstance(value, dict) and value.get("value") == NOT_COMPUTED:
        _keys(value, path, [*identity, *stats_keys])
        for key in stats_keys:
            _equal(value[key], NOT_COMPUTED, f"{path}.{key}")
    else:
        optional = ["interval_90", "within_3_percent"]
        required = [*identity, *stats_keys]
        if utility:
            required.append("replicates_second_not_positive")
        _keys(value, path, required, optional)
        relative = value["relative"]
        _kind(relative, bool, f"{path}.relative")
        if relative and not utility:
            raise ResultsRefused(f"{path}: only a utility contrast is relative")
        if relative != ("interval_90" in value) or relative != ("within_3_percent" in value):
            raise ResultsRefused(f"{path}: interval_90 and within_3_percent iff relative")
        _number(value["value"], f"{path}.value")
        _interval(value["interval_95"], f"{path}.interval_95")
        _number(value["p"], f"{path}.p")
        _number(value["mdd"], f"{path}.mdd")
        if family == "holm":
            _number(value["p_holm"], f"{path}.p_holm")
        if relative:
            _interval(value["interval_90"], f"{path}.interval_90")
            _kind(value["within_3_percent"], bool, f"{path}.within_3_percent")
        if utility:
            _kind(value["replicates_second_not_positive"], int, f"{path}.replicates")
        seeds, rule, label = value["seeds"], value["seed_rule"], value["label"]
        if spec.seeded and (family is not None or spec.statistic is not None):
            for i, s in enumerate(_list(seeds, f"{path}.seeds", len(SEEDS))):
                _number(s, f"{path}.seeds[{i}]")
        elif seeds is not None:
            raise ResultsRefused(f"{path}.seeds: expected null, got {seeds!r}")
        if family is not None and spec.seeded:
            _kind(rule, bool, f"{path}.seed_rule")
        elif rule is not None:
            raise ResultsRefused(f"{path}.seed_rule: expected null, got {rule!r}")
        if labelled:
            if label not in LABELS:
                raise ResultsRefused(f"{path}.label: expected one of {LABELS}, got {label!r}")
        elif label is not None:
            raise ResultsRefused(f"{path}.label: expected null, got {label!r}")
    for key, expected in identity.items():
        _equal(value[key], expected, f"{path}.{key}")


def _contrasts(
    value: Any, path: str, specs: Sequence[Spec], family: str | None, utility: bool
) -> None:
    for i, (item, spec) in enumerate(zip(_list(value, path, len(specs)), specs, strict=True)):
        _contrast(item, f"{path}[{i}]", spec, family, utility, labelled=family is not None)


def _by_model(value: Any, path: str, keys: Sequence[str]) -> dict[str, Any]:
    _keys(value, path, keys)
    found: dict[str, Any] = value
    return found


def _check_h1(h1: Any, path: str) -> None:
    keys = ["family", "models", "log_loss_contrasts", "ctr_auc", "cvr_auc", "esmm_pub", "per_day"]
    _keys(h1, path, keys)
    _contrasts(h1["family"], f"{path}.family", auc_specs(), "holm", utility=False)
    models = _by_model(h1["models"], f"{path}.models", MODELS)
    for m in MODELS:
        _keys(models[m], f"{path}.models.{m}", ["auc", "log_loss", "mean_ratio", "ece"])
        for statistic in ("auc", "log_loss", "mean_ratio"):
            _level(models[m][statistic], f"{path}.models.{m}.{statistic}")
        _number(models[m]["ece"], f"{path}.models.{m}.ece")
    _contrasts(h1["log_loss_contrasts"], f"{path}.log_loss_contrasts", auc_specs(), None, False)
    for key, names in (("ctr_auc", (ESMM, "ctr_deepfm")), ("cvr_auc", (ESMM, "cvr_deepfm"))):
        levels = _by_model(h1[key], f"{path}.{key}", names)
        for name in names:
            _level(levels[name], f"{path}.{key}.{name}")
    pub = h1["esmm_pub"]
    _keys(pub, f"{path}.esmm_pub", ["auc", "contrast", "paper_gain"])
    _level(pub["auc"], f"{path}.esmm_pub.auc")
    _contrast(pub["contrast"], f"{path}.esmm_pub.contrast", esmm_pub_spec(), None, False, False)
    _equal(pub["paper_gain"], ESMM_PAPER_GAIN, f"{path}.esmm_pub.paper_gain")
    _per_day(h1["per_day"], f"{path}.per_day", "auc", [s.name for s in auc_specs()])


def _per_day(value: Any, path: str, levels: str, contrasts: Sequence[str]) -> None:
    if not isinstance(value, list) or not value:
        raise ResultsRefused(f"{path}: expected a list of days, got {value!r}")
    days = []
    for i, day in enumerate(value):
        p = f"{path}[{i}]"
        _keys(day, p, ["day", levels, "contrasts"])
        _kind(day["day"], int, f"{p}.day")
        days.append(day["day"])
        _keys(day[levels], f"{p}.{levels}", MODELS)
        for m in MODELS:
            _number(day[levels][m], f"{p}.{levels}.{m}")
        _keys(day["contrasts"], f"{p}.contrasts", contrasts)
        for name in contrasts:
            _number(day["contrasts"][name], f"{p}.contrasts.{name}")
    if days != sorted(set(days)):
        raise ResultsRefused(f"{path}: days {days} not in ascending order")


def _check_int8(int8: Any, path: str) -> None:
    _keys(int8, path, MODELS)
    for m in MODELS:
        _keys(int8[m], f"{path}.{m}", ["auc", "log_loss"])
        for statistic in ("auc", "log_loss"):
            spec = int8_spec(m, statistic)
            _contrast(int8[m][statistic], f"{path}.{m}.{statistic}", spec, None, False, False)


def _check_h2(h2: Any, path: str, dry_run: bool) -> None:
    _keys(h2, path, ["ratio", "cvr_deepfm_ratio", "pctr_mean_ratios", "validation_ratio"])
    ratio = h2["ratio"]
    _level(ratio, f"{path}.ratio", ["label"])
    if ratio != NOT_COMPUTED and ratio["label"] not in H2_LABELS:
        raise ResultsRefused(f"{path}.ratio.label: expected one of {H2_LABELS}")
    _level(h2["cvr_deepfm_ratio"], f"{path}.cvr_deepfm_ratio")
    ratios = _by_model(h2["pctr_mean_ratios"], f"{path}.pctr_mean_ratios", (ESMM, "ctr_deepfm"))
    for name in (ESMM, "ctr_deepfm"):
        _level(ratios[name], f"{path}.pctr_mean_ratios.{name}")
    validation = h2["validation_ratio"]
    if dry_run:
        _equal(validation, None, f"{path}.validation_ratio")
    else:
        _level(validation, f"{path}.validation_ratio", ["dry_run_sha256"])


def _agreement(value: Any, path: str, specs: Sequence[Spec], categories: Sequence[str]) -> None:
    _keys(value, path, [s.name for s in specs])
    for spec in specs:
        if value[spec.name] not in (*categories, NOT_COMPUTED):
            raise ResultsRefused(f"{path}.{spec.name}: expected one of {categories}")


def _check_h3(h3: Any, path: str) -> None:
    keys = ["family", "beta_inf", "utilities", "raw", "u_a", "win_rates", "per_day", "agreement"]
    _keys(h3, path, keys, ["go_scores"])
    _contrasts(h3["family"], f"{path}.family", utility_specs("1000"), "holm", utility=True)
    _contrasts(h3["beta_inf"], f"{path}.beta_inf", utility_specs("inf"), "unadjusted", True)
    utilities = _by_model(h3["utilities"], f"{path}.utilities", MODELS)
    for m in MODELS:
        _keys(utilities[m], f"{path}.utilities.{m}", BETAS)
        for beta in BETAS:
            _level(utilities[m][beta], f"{path}.utilities.{m}.{beta}")
    for key in ("raw", "u_a"):
        _keys(h3[key], f"{path}.{key}", BETAS)
        for beta in BETAS:
            p = f"{path}.{key}.{beta}"
            _keys(h3[key][beta], p, ["utilities", "contrasts"])
            _keys(h3[key][beta]["utilities"], f"{p}.utilities", MODELS)
            for m in MODELS:
                _level(h3[key][beta]["utilities"][m], f"{p}.utilities.{m}")
            _contrasts(
                h3[key][beta]["contrasts"], f"{p}.contrasts", utility_specs(beta), None, True
            )
    _keys(h3["win_rates"], f"{path}.win_rates", MODELS)
    for m in MODELS:
        _number(h3["win_rates"][m], f"{path}.win_rates.{m}")
    _per_day(h3["per_day"], f"{path}.per_day", "utilities", [s.name for s in utility_specs()])
    _agreement(h3["agreement"], f"{path}.agreement", utility_specs("1000"), AGREEMENT)
    if "go_scores" in h3:
        go = h3["go_scores"]
        _keys(go, f"{path}.go_scores", ["beta_inf", "agreement"])
        specs = utility_specs("inf")
        _contrasts(go["beta_inf"], f"{path}.go_scores.beta_inf", specs, "unadjusted", True)
        _keys(go["agreement"], f"{path}.go_scores.agreement", [str(r) for r in R_VALUES])
        for r in R_VALUES:
            p = f"{path}.go_scores.agreement.{r}"
            _agreement(go["agreement"][str(r)], p, utility_specs(r=r, pacer=DUAL), BUDGET_AGREEMENT)


PACER_ITEMS = (
    "model",
    "seed",
    "r",
    "pacer",
    "slices",
    "campaign_days",
    "binding",
    "utility",
    "value",
    "spend",
    "median_spend_ratio",
    "share_binding_spend_ratio_at_least_0_95",
    "mean_tau",
)


def _check_h4(h4: Any, path: str) -> None:
    _keys(h4, path, ["family", "pacers", "slices_96"])
    _contrasts(h4["family"], f"{path}.family", pacer_specs(), "holm", utility=True)
    expected = [
        (m, r, pacer, s) for m in MODELS for r in R_VALUES for pacer in PACERS for s in SLICES
    ]
    pacers = _list(h4["pacers"], f"{path}.pacers", len(expected))
    for i, (item, (m, r, pacer, s)) in enumerate(zip(pacers, expected, strict=True)):
        p = f"{path}.pacers[{i}]"
        _keys(item, p, PACER_ITEMS)
        _equal(
            [item["model"], item["seed"], item["r"], item["pacer"], item["slices"]],
            [m, None if m == LR else 0, r, pacer, s],
            p,
        )
        for key in PACER_ITEMS[5:]:
            if key == "share_binding_spend_ratio_at_least_0_95" and item[key] is None:
                continue
            _number(item[key], f"{p}.{key}")
    _contrasts(h4["slices_96"], f"{path}.slices_96", slices_96_specs(), None, utility=True)


def _check_h5(h5: Any, path: str) -> None:
    _keys(h5, path, ["family", "pid", "agreement"])
    f4 = [s for r in R_VALUES for s in utility_specs(r=r, pacer=DUAL)]
    pid = [s for r in R_VALUES for s in utility_specs(r=r, pacer=PID)]
    _contrasts(h5["family"], f"{path}.family", f4, "holm", utility=True)
    _contrasts(h5["pid"], f"{path}.pid", pid, None, utility=True)
    _keys(h5["agreement"], f"{path}.agreement", [str(r) for r in R_VALUES])
    for r in R_VALUES:
        specs = utility_specs(r=r, pacer=DUAL)
        _agreement(h5["agreement"][str(r)], f"{path}.agreement.{r}", specs, BUDGET_AGREEMENT)
