"""The in-study models: LR, DeepFM and ESMM (METHODS 5.2 to 5.4 and 11; D030, D031, D035,
D037).

Every model maps int64 indices `[n, 11]`, as `features.encode` gives them, to float32
probabilities `[n]`; ESMM returns `pctr`, `pcvr` and `pctcvr`. A buffer of field offsets turns
field `f`'s index into a row of one table that holds every field's rows, so index 0 of a field
is a row like any other; an index at or past its field's size would read the next field's rows,
so `check_indices` stops it. `save` and `load` keep a model with what rebuilds it, and
`export_onnx` writes the serving graph, each in bytes that depend only on the weights.
"""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn

# D031: FuxiCTR's initialisation, the BARS benchmark's code.
INIT_STD = 1e-4
# METHODS 5.2.
LR_MAX_ITER = 1_000
ONNX_INPUT = "x"


def field_offsets(sizes: Sequence[int]) -> torch.Tensor:
    """The first table row of each field: 0, then the running sum of the earlier sizes."""
    return torch.tensor([0, *np.cumsum(sizes[:-1], dtype=np.int64)], dtype=torch.int64)


def check_indices(x: npt.NDArray[np.integer[Any]], sizes: Sequence[int]) -> None:
    """Stop unless `x` has one column per field and every index of field `j` is in
    `[0, sizes[j])`: past the end, field `j`'s index would read field `j + 1`'s rows."""
    if x.ndim != 2 or x.shape[1] != len(sizes):
        raise IndexError(f"indices of shape {x.shape}; expected [n, {len(sizes)}]")
    for j, size in enumerate(sizes):
        low, high = int(x[:, j].min(initial=0)), int(x[:, j].max(initial=0))
        if low < 0 or high >= size:
            raise IndexError(
                f"field {j}: indices {low} to {high}; its table has {size} rows, 0 to {size - 1}"
            )


def fm_term(e: torch.Tensor) -> torch.Tensor:
    """`sum_{f < g} <e_f, e_g>` per row of `e` `[n, fields, k]` (DeepFM Eq. 2), as
    `0.5 sum_k ((sum_f e_fk)^2 - sum_f e_fk^2)`: the square of the sum counts every pair twice
    and each field with itself once."""
    s = e.sum(1)
    return 0.5 * (s * s - (e * e).sum(1)).sum(1)


def bce(logit: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy of `sigmoid(logit)` against `label`, from the logit."""
    return F.binary_cross_entropy_with_logits(logit, label.to(logit.dtype))


def ctcvr_loss(logit_ctr: torch.Tensor, logit_cvr: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy of `pCTCVR = sigmoid(a) sigmoid(b)` against `y`.

    `log pCTCVR = logsigmoid(a) + logsigmoid(b)` and `log(1 - pCTCVR) = log(-expm1(log pCTCVR))`
    stay finite where the float32 product of two sigmoids rounds to 1: up to logits near 100,
    where `logsigmoid` itself rounds to 0.
    """
    y = y.to(logit_ctr.dtype)
    log_p = F.logsigmoid(logit_ctr) + F.logsigmoid(logit_cvr)
    return -(y * log_p + (1 - y) * torch.log(-torch.expm1(log_p))).mean()


def esmm_loss(
    logit_ctr: torch.Tensor, logit_cvr: torch.Tensor, click: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """ESMM Eq. 3 divided by the number of rows: the CTR loss on `click` plus the CTCVR loss on
    `y`, both over every row; no loss on `pCVR` (METHODS 5.4)."""
    return bce(logit_ctr, click) + ctcvr_loss(logit_ctr, logit_cvr, y)


def embedding_penalty(e: torch.Tensor, lam: float) -> torch.Tensor:
    """D030: `lam` times the sum of squares of the rows of `V` looked up in the batch, each
    lookup counted (a row looked up twice counts twice), divided by the batch size. `w` and the
    MLP carry no penalty."""
    return lam * (e * e).sum() / e.shape[0]


class Tower(nn.Module):
    """First-order weights `w`, a bias and an MLP over the concatenated field embeddings (ReLU
    and dropout per hidden layer, one output, no sigmoid); its logit adds the FM term it is
    given: `y_FM + y_DNN` of DeepFM Eq. 1."""

    def __init__(
        self, rows: int, fields: int, k: int, hidden: Sequence[int], dropout: float
    ) -> None:
        super().__init__()
        self.w = nn.Embedding(rows, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        layers: list[nn.Module] = []
        width = fields * k
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, rows: torch.Tensor, e: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
        first_order = self.w(rows).sum((1, 2))
        dnn = self.mlp(e.flatten(1)).squeeze(1)
        logit: torch.Tensor = self.bias + first_order + fm + dnn
        return logit


def initialise(module: nn.Module) -> None:
    """D031: every embedding (`V` and `w`) from N(0, 1e-4^2), Linear weights by
    `xavier_normal_`, zero biases; the towers' biases start at 0."""
    for m in module.modules():
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=INIT_STD)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)


class Network(nn.Module):
    """One embedding table `V` shared by the FM term and the MLPs, and `towers` DeepFM towers."""

    kind = ""
    towers_count = 0
    offsets: torch.Tensor

    def __init__(self, sizes: Sequence[int], k: int, hidden: Sequence[int], dropout: float) -> None:
        super().__init__()
        self.args: dict[str, Any] = {
            "sizes": [int(s) for s in sizes],
            "k": int(k),
            "hidden": [int(h) for h in hidden],
            "dropout": float(dropout),
        }
        rows = sum(self.args["sizes"])
        self.register_buffer("offsets", field_offsets(self.args["sizes"]))
        self.v = nn.Embedding(rows, k)
        self.towers = nn.ModuleList(
            Tower(rows, len(sizes), k, hidden, dropout) for _ in range(self.towers_count)
        )
        initialise(self)

    def logits(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Each tower's logit, and the looked-up rows of `V` `[n, fields, k]`. In training mode
        the indices are checked first (`check_indices`); every kept value has training rows, so
        sizes that are too small stop the first epoch. Eval mode, which the export traces, does
        not check."""
        if self.training:
            check_indices(x.numpy(), self.args["sizes"])
        rows = x + self.offsets
        e = self.v(rows)
        fm = fm_term(e)
        return [tower(rows, e, fm) for tower in self.towers], e


class DeepFM(Network):
    """METHODS 5.3: `p = sigmoid(y_FM + y_DNN)`."""

    kind = "deepfm"
    towers_count = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (logit,), _ = self.logits(x)
        return torch.sigmoid(logit)

    def objective(self, x: torch.Tensor, label: torch.Tensor, lam: float = 0.0) -> torch.Tensor:
        """The training loss: mean BCE from the logits on `label` plus the embedding penalty;
        `lam = 0` leaves the penalty out. Not D032's log loss: early stopping and selection use
        `stats.log_loss` on `forward`'s float32 outputs (D032, D033)."""
        (logit,), e = self.logits(x)
        loss = bce(logit, label)
        return loss + embedding_penalty(e, lam) if lam else loss


class ESMM(Network):
    """METHODS 5.4: CTR and CVR towers on one `V`; `pCTCVR = pCTR x pCVR`."""

    kind = "esmm"
    towers_count = 2

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`pctr`, `pcvr` and `pctcvr`, the last a float32 product inside the model (D035)."""
        (logit_ctr, logit_cvr), _ = self.logits(x)
        pctr, pcvr = torch.sigmoid(logit_ctr), torch.sigmoid(logit_cvr)
        return pctr, pcvr, pctr * pcvr

    def objective(
        self, x: torch.Tensor, click: torch.Tensor, y: torch.Tensor, lam: float = 0.0
    ) -> torch.Tensor:
        """The training loss: `esmm_loss` from the logits plus the embedding penalty, counted
        once for the one `V`; `lam = 0` leaves the penalty out. Not D032's log loss: early
        stopping and selection use `stats.log_loss` on `forward`'s float32 outputs (D032,
        D033)."""
        (logit_ctr, logit_cvr), e = self.logits(x)
        loss = esmm_loss(logit_ctr, logit_cvr, click, y)
        return loss + embedding_penalty(e, lam) if lam else loss


# In-study logistic regression (METHODS 5.2; D037).


def one_hot(x: npt.NDArray[np.integer[Any]], sizes: Sequence[int]) -> sp.csr_matrix:
    """The CSR one-hot matrix of `x` `[n, fields]`, one column per table row. `x + offsets` in
    row-major order is already CSR order, so its copy is the index array."""
    check_indices(x, sizes)
    n, fields = x.shape
    indices = x.astype(np.int32)
    indices += np.array([0, *np.cumsum(sizes[:-1])], dtype=np.int32)
    indptr = np.arange(0, n * fields + 1, fields, dtype=np.int32)
    data = np.ones(n * fields, dtype=np.float64)
    return sp.csr_matrix((data, indices.ravel(), indptr), shape=(n, sum(sizes)))


class LR(nn.Module):
    """Coefficients in float64 for every table row and an intercept: `p = sigmoid(intercept +
    the sum of the row's 11 coefficients)`, computed in float64 and returned as float32."""

    kind = "lr"
    offsets: torch.Tensor
    coef: torch.Tensor
    intercept: torch.Tensor

    def __init__(self, sizes: Sequence[int]) -> None:
        super().__init__()
        self.args: dict[str, Any] = {"sizes": [int(s) for s in sizes]}
        self.register_buffer("offsets", field_offsets(self.args["sizes"]))
        self.register_buffer("coef", torch.zeros(sum(self.args["sizes"]), dtype=torch.float64))
        self.register_buffer("intercept", torch.zeros((), dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.intercept + self.coef[x + self.offsets].sum(1)
        return torch.sigmoid(z).to(torch.float32)


def fit_lr(
    x: npt.NDArray[np.integer[Any]], y: npt.NDArray[np.int8], sizes: Sequence[int], c: float
) -> tuple[LR, dict[str, Any]]:
    """scikit-learn's L2 logistic regression by lbfgs at `C = c` on the one-hot fields with an
    intercept (METHODS 5.2); returns the model and its iterations and warnings, recorded as
    the anchor's are. Reaching `max_iter` is recorded, not a stop (D037)."""
    model = LogisticRegression(solver="lbfgs", l1_ratio=0, C=c, max_iter=LR_MAX_ITER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(one_hot(x, sizes), y)
    lr = LR(sizes)
    lr.coef.copy_(torch.from_numpy(model.coef_[0]))
    lr.intercept.fill_(float(model.intercept_[0]))
    return lr, {
        "n_iter": int(model.n_iter_[0]),
        "warnings": sorted({str(w.message) for w in caught}),
    }


# Files and the serving export.

KINDS: dict[str, type[nn.Module]] = {"deepfm": DeepFM, "esmm": ESMM, "lr": LR}


def save(model: DeepFM | ESMM | LR, path: Path) -> None:
    """The kind, the arguments that rebuild the model and its state, by `torch.save`.

    Given a path, `torch.save` names the archive's records after the file; given an open file,
    it names them "archive" and streams them, so the bytes depend only on the model.
    """
    saved = {"kind": model.kind, "args": model.args, "state": model.state_dict()}
    with path.open("wb") as f:
        torch.save(saved, f)


def load(path: Path) -> nn.Module:
    """The model `save` wrote, in eval mode. It is built on the meta device and takes the saved
    tensors, so loading draws nothing from torch's random generator."""
    saved = torch.load(path, weights_only=True)
    with torch.device("meta"):
        model = KINDS[saved["kind"]](**saved["args"])
    model.load_state_dict(saved["state"], assign=True)
    return model.eval()


def output_names(model: nn.Module) -> list[str]:
    return ["pctr", "pcvr", "pctcvr"] if isinstance(model, ESMM) else ["p"]


def clear_metadata(model: onnx.ModelProto) -> None:
    """Clear every `metadata_props` of the model, its graphs, nodes, values and initializers.
    The exporter writes there the exported program's signature and, per node, the source file,
    line and call stack, which change with the checkout and the code, not with the weights."""

    def clear_graph(graph: onnx.GraphProto) -> None:
        graph.ClearField("metadata_props")
        for value in [*graph.input, *graph.output, *graph.value_info, *graph.initializer]:
            value.ClearField("metadata_props")
        for node in graph.node:
            node.ClearField("metadata_props")
            for attribute in node.attribute:
                for sub in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                    clear_graph(sub)

    model.ClearField("metadata_props")
    clear_graph(model.graph)
    for function in model.functions:
        function.ClearField("metadata_props")
        for node in function.node:
            node.ClearField("metadata_props")


def drop_initializer_shapes(graph: onnx.GraphProto) -> None:
    """Remove the `value_info` entries that name initializers. The exporter writes one per
    weight; `quantize_dynamic` rewrites a Gemm with `transB = 1` as a MatMul by transposing its
    weight in place without updating that entry, and the shape inference it runs next stops on
    the stale shape. An initializer holds its own shape, so the graph computes the same."""
    names = {i.name for i in graph.initializer}
    kept = [v for v in graph.value_info if v.name not in names]
    graph.ClearField("value_info")
    graph.value_info.extend(kept)


def export_onnx(model: DeepFM | ESMM | LR, path: Path) -> None:
    """`torch.onnx.export` with torch 2.15.0's default exporter (METHODS 11): input int64
    `[n, fields]` with a dynamic `n`, float32 `[n]` outputs, the model in eval mode. LR's graph
    keeps its float64 coefficients: gathered, summed, the intercept added, a sigmoid, then a cast
    to float32 (D035, D055).

    The weights stay inside the one file (by default they go to `<name>.data`, named from the
    `.onnx` file) and the metadata is cleared, so the bytes depend only on the model, not on the
    file's name, its directory or the code's line numbers. The weights' shape entries are
    dropped so that the registered int8 call runs (`drop_initializer_shapes`)."""
    fields = len(model.args["sizes"])
    example = torch.zeros((2, fields), dtype=torch.int64)
    torch.onnx.export(
        model.eval(),
        (example,),
        str(path),
        input_names=[ONNX_INPUT],
        output_names=output_names(model),
        dynamic_shapes={ONNX_INPUT: {0: torch.export.Dim("n")}},
        external_data=False,
    )
    exported = onnx.load(str(path))
    clear_metadata(exported)
    drop_initializer_shapes(exported.graph)
    onnx.save(exported, str(path))
