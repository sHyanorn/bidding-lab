"""Every output of PREREGISTRATION 8 and 9 from the tables of one role (D075 to D078).

The statistics stages of the pipeline (D074) call one function each: `stats_h1` (H1 and the int8
change), `stats_h2`, `stats_h3` and `stats_pacing` (H4, H5 and the 96-slice run). Each takes arrays
the stage's child has read and checked, opens no file, and returns its part of the results file;
`hypotheses` joins the four parts and adds the agreement tables, which read labels of two
stages. `check_results` checks a results file for every key of D075.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab.anchor import REPLICATES

LR, PROD, ESMM = "lr", "prod", "esmm"
MODELS = (LR, PROD, ESMM)
NONE, PID, DUAL = "none", "pid", "dual"
PACERS = (NONE, PID, DUAL)
R_VALUES = (0.25, 0.5)
SLICES = (24, 96)
BETAS = ("1000", "inf")
SEEDS = range(5)
NOT_COMPUTED = "not computed"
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


# The statistics stages (D074 to D078).


def stats_h1(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
    int8_not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h1": ..., "int8": ...}` (D077). `not_computed` names the models S8 leaves without Python
    float32 scores, `int8_not_computed` those without int8 scores (D074)."""
    raise NotImplementedError("stats_h1")


def stats_h2(
    rows: Rows,
    scores: Scores,
    graphs: Graphs,
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h2": ...}` (D077), with `validation_ratio` null; `hypotheses` sets it."""
    raise NotImplementedError("stats_h2")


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
    """`{"h3": ...}` (D078) without the agreement tables, which `hypotheses` adds. `go_scores`,
    given only when Go's scores of record differ from Python's (D056), adds
    `go_scores.beta_inf`."""
    raise NotImplementedError("stats_h3")


def stats_pacing(
    rows: Rows,
    replays: Mapping[ReplayKey, Replay],
    replicates: int = REPLICATES,
    not_computed: Collection[str] = (),
) -> dict[str, Any]:
    """`{"h4": ..., "h5": ...}` (D078) without H5's agreement table, which `hypotheses` adds.
    `not_computed` names the models S8 leaves without Go scores or replays (D074)."""
    raise NotImplementedError("stats_pacing")


def hypotheses(
    parts: Mapping[str, Mapping[str, Any]], validation_ratio: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """`h1` to `h5` and `int8` of the results file from the four statistics stages' outputs, by
    stage name, with the agreement tables of H1 and H3 and of H3 and H5 (D078). In the main read
    `validation_ratio` is `{"value", "interval_95", "dry_run_sha256"}`: `R` of
    `records/dry-run.json` and that file's SHA-256 (D075); null in the dry run."""
    raise NotImplementedError("hypotheses")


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
    for key in ("versions", "rows", "conditions"):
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
    if value == NOT_COMPUTED:
        return
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ResultsRefused(f"{path}: expected a number or {NOT_COMPUTED!r}, got {value!r}")


def _interval(value: Any, path: str) -> None:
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


def slices_96_specs() -> list[Spec]:
    """F3's and F4's contrasts at 96 slices, reported without labels (D078)."""
    return pacer_specs(96) + [
        s for r in R_VALUES for s in utility_specs(r=r, pacer=DUAL, slices=96)
    ]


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
