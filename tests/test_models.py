import hashlib
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from torch import nn

from bidding_lab.models import (
    ESMM,
    LR,
    DeepFM,
    bce,
    check_indices,
    ctcvr_loss,
    embedding_penalty,
    esmm_loss,
    export_onnx,
    fit_lr,
    fm_term,
    load,
    one_hot,
    save,
)

SIZES = [5, 3, 4, 2, 6, 3, 2, 4, 3, 5, 24]
OFFSETS = np.concatenate([[0], np.cumsum(SIZES[:-1])])
NETWORKS = [DeepFM, ESMM]


@pytest.fixture(autouse=True)
def deterministic() -> Iterator[None]:
    """Every test runs as the fits do, with deterministic algorithms (METHODS 5.5)."""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(before)


def batch(n: int, seed: int = 0, sizes: Sequence[int] = SIZES) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, s, (n,), generator=g) for s in sizes], 1)


def outputs(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    found = model(x)
    return tuple(found) if isinstance(found, tuple) else (found,)


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


# The FM term and the forward pass (METHODS 5.3 and 5.4).


def test_fm_term_is_the_sum_over_pairs_f_below_g() -> None:
    e = torch.randn(5, 4, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    pairs = [
        sum(float(e[i, f] @ e[i, g]) for f in range(4) for g in range(f + 1, 4)) for i in range(5)
    ]
    torch.testing.assert_close(fm_term(e), torch.tensor(pairs, dtype=torch.float64))


def test_deepfm_forward_equals_a_hand_forward() -> None:
    v = [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6], [0.7, -0.8], [0.9, 1.0]]
    w = [0.01, -0.02, 0.03, -0.04, 0.05]
    w1 = [[0.1, 0.2, -0.3, 0.4], [-0.5, 0.6, 0.7, -0.8]]
    b1 = [0.05, -0.05]
    w2, b2, bias = [1.5, -2.0], 0.2, 0.1
    model = DeepFM([2, 3], 2, [2], 0.0).double()
    tower: Any = model.towers[0]
    f64 = torch.float64
    with torch.no_grad():
        model.v.weight.copy_(torch.tensor(v, dtype=f64))
        tower.w.weight.copy_(torch.tensor(w, dtype=f64).unsqueeze(1))
        tower.bias.fill_(bias)
        tower.mlp[0].weight.copy_(torch.tensor(w1, dtype=f64))
        tower.mlp[0].bias.copy_(torch.tensor(b1, dtype=f64))
        tower.mlp[3].weight.copy_(torch.tensor([w2], dtype=f64))
        tower.mlp[3].bias.fill_(b2)

    def by_hand(row: list[int]) -> float:
        rows = [row[0], 2 + row[1]]
        e = [v[r] for r in rows]
        fm = sum(a * b for a, b in zip(e[0], e[1], strict=True))
        inputs = e[0] + e[1]
        hidden = [
            max(0.0, sum(a * b for a, b in zip(w1[j], inputs, strict=True)) + b1[j]) for j in (0, 1)
        ]
        dnn = w2[0] * hidden[0] + w2[1] * hidden[1] + b2
        return sigmoid(bias + w[rows[0]] + w[rows[1]] + fm + dnn)

    x = [[1, 2], [0, 0], [1, 1]]
    expected = torch.tensor([by_hand(r) for r in x], dtype=torch.float64)
    torch.testing.assert_close(model(torch.tensor(x)), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("network", NETWORKS)
def test_outputs_are_float32_n_and_pctcvr_is_the_product(network: type[DeepFM | ESMM]) -> None:
    model = network(SIZES, 4, [8], 0.0).eval()
    with torch.no_grad():
        found = outputs(model, batch(9))
    assert [(o.dtype, tuple(o.shape)) for o in found] == [(torch.float32, (9,))] * len(found)
    if network is ESMM:
        pctr, pcvr, pctcvr = found
        assert torch.equal(pctcvr, pctr * pcvr)


@pytest.mark.parametrize("network", NETWORKS)
def test_eval_mode_predicts_the_same_twice(network: type[DeepFM | ESMM]) -> None:
    torch.manual_seed(0)
    model, x = network(SIZES, 4, [16, 8], 0.5), batch(64)
    with torch.no_grad():
        assert outputs(model, x)[0].tolist() != outputs(model, x)[0].tolist()  # dropout on
        model.eval()
        first, second = outputs(model, x), outputs(model, x)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_initialisation_follows_fuxictr() -> None:
    torch.manual_seed(0)
    model = ESMM([50_000, 50_000], 8, [64], 0.0)
    towers: list[Any] = list(model.towers)

    def std(p: torch.Tensor) -> float:
        return float(p.detach().std())

    assert std(model.v.weight) == pytest.approx(1e-4, rel=0.02)
    for tower in towers:
        assert std(tower.w.weight) == pytest.approx(1e-4, rel=0.02)
        assert not tower.bias.any()
        first, last = tower.mlp[0], tower.mlp[3]
        assert std(first.weight) == pytest.approx(math.sqrt(2 / (16 + 64)), rel=0.1)
        assert not first.bias.any() and not last.bias.any()


@torch.no_grad()
def test_esmm_outputs_and_training_loss_follow_their_towers() -> None:
    torch.manual_seed(0)
    model = ESMM(SIZES, 4, [8], 0.0).double()
    for p in model.parameters():
        p.normal_(0, 0.1)
    towers: list[Any] = list(model.towers)
    towers[0].bias.fill_(8.0)  # the CTR tower
    towers[1].bias.fill_(-8.0)  # the CVR tower
    x, n = batch(64), 64
    pctr, pcvr, pctcvr = model(x)
    assert (pctr > 0.99).all() and (pcvr < 0.01).all()
    g = torch.Generator().manual_seed(2)
    click = (torch.rand(n, generator=g, dtype=torch.float64) < 0.5).double()
    y = click * (torch.rand(n, generator=g, dtype=torch.float64) < 0.5).double()
    assert 0 < y.sum() < click.sum() < n
    c, t, p, q = click.numpy(), y.numpy(), pctr.numpy(), pctcvr.numpy()
    ctr = -np.mean(c * np.log(p) + (1 - c) * np.log1p(-p))
    ctcvr = -np.mean(t * np.log(q) + (1 - t) * np.log1p(-q))
    lam, v = 0.1, model.v.weight.numpy()
    penalty = lam * (v[x.numpy() + OFFSETS] ** 2).sum() / n
    found = float(model.objective(x, click, y, lam))
    assert found == pytest.approx(ctr + ctcvr + penalty, rel=1e-10)


# Losses (METHODS 5.4 and 5.5).


def test_esmm_loss_is_eq_3_over_n_on_a_hand_batch() -> None:
    # An unclicked row, a converted click, an unconverted click and another unclicked row.
    a, b = [-1.2, 0.8, 1.5, -0.3], [0.4, 2.0, -1.0, -2.5]
    click, y = [0, 1, 1, 0], [0, 1, 0, 0]
    ctr = sum(
        -(c * math.log(sigmoid(ai)) + (1 - c) * math.log(1 - sigmoid(ai)))
        for ai, c in zip(a, click, strict=True)
    )
    ctcvr = sum(
        -(
            yi * math.log(sigmoid(ai) * sigmoid(bi))
            + (1 - yi) * math.log(1 - sigmoid(ai) * sigmoid(bi))
        )
        for ai, bi, yi in zip(a, b, y, strict=True)
    )

    def t(values: list[float] | list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float64)

    found = esmm_loss(t(a), t(b), t(click), t(y))
    assert float(found) == pytest.approx((ctr + ctcvr) / 4, rel=1e-12)


def test_saturated_logits_give_a_finite_loss() -> None:
    # A converted and an unconverted click at logits (40, 40); in float64 the reference uses
    # 1 - s(a) s(b) = (e^-a + e^-b + e^-(a+b)) / ((1 + e^-a)(1 + e^-b)), since s(40) rounds to 1.
    log_s = -math.log1p(math.exp(-40))
    log_1m = math.log(2 * math.exp(-40) + math.exp(-80)) + 2 * log_s
    expected = (-log_s + -2 * log_s) / 2 + (-log_s + -log_1m) / 2
    logits = torch.full((2,), 40.0)
    found = esmm_loss(logits, logits, torch.tensor([1.0, 1.0]), torch.tensor([1.0, 0.0]))
    assert math.isfinite(float(found))
    assert float(found) == pytest.approx(expected, rel=1e-6)


class Objective(nn.Module):
    """A model's training loss as a module, for `functional_call`."""

    def __init__(self, model: DeepFM | ESMM, *labels: torch.Tensor, lam: float) -> None:
        super().__init__()
        self.model, self.labels, self.lam = model, labels, lam

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.model, ESMM):
            return self.model.objective(x, self.labels[0], self.labels[1], self.lam)
        return self.model.objective(x, self.labels[0], self.lam)


@pytest.mark.parametrize("network", NETWORKS)
def test_gradients_match_finite_differences(network: type[DeepFM | ESMM]) -> None:
    torch.manual_seed(0)
    model = network([3, 4], 2, [3], 0.0).double()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.5)  # away from the ReLU kink, which finite differences cannot cross
    click = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    labels = (click, click * torch.tensor([1.0, 0, 0, 1, 1])) if network is ESMM else (click,)
    objective = Objective(model, *labels, lam=0.3)
    x = torch.tensor([[0, 1], [2, 3], [1, 1], [0, 3], [0, 1]])
    names = [f"model.{n}" for n, _ in model.named_parameters()]
    inputs = tuple(p.detach().clone().requires_grad_(True) for p in model.parameters())

    def loss(*params: torch.Tensor) -> torch.Tensor:
        found: torch.Tensor = torch.func.functional_call(
            objective, dict(zip(names, params, strict=True)), (x,)
        )
        return found

    assert torch.autograd.gradcheck(loss, inputs)


def test_esmm_has_one_embedding_table() -> None:
    model = ESMM(SIZES, 4, [8], 0.0)
    tables = [n for n, p in model.named_parameters() if p.shape == (sum(SIZES), 4)]
    assert tables == ["v.weight"]


def grads(module: nn.Module) -> list[bool]:
    return [p.grad is not None and bool(p.grad.any()) for p in module.parameters()]


def test_the_ctcvr_term_trains_both_towers_and_the_ctr_term_only_its_own() -> None:
    torch.manual_seed(0)
    model, x = ESMM(SIZES, 4, [16], 0.0), batch(256)
    g = torch.Generator().manual_seed(1)
    click = (torch.rand(256, generator=g) < 0.4).float()
    y = click * (torch.rand(256, generator=g) < 0.3).float()
    (a, b), _ = model.logits(x)
    torch.autograd.backward(ctcvr_loss(a, b, y))
    assert model.v.weight.grad is not None and model.v.weight.grad.any()
    assert all(grads(model.towers[0])) and all(grads(model.towers[1]))
    model.zero_grad(set_to_none=True)
    (a, _), _ = model.logits(x)
    torch.autograd.backward(bce(a, click))
    assert all(grads(model.towers[0]))
    assert not any(grads(model.towers[1]))


@torch.no_grad()
def test_the_penalty_counts_each_lookup_and_no_other_row() -> None:
    model = DeepFM([3, 4], 2, [2], 0.0).double()
    v = model.v.weight
    v.copy_(torch.arange(14.0).reshape(7, 2) / 10)
    x = torch.tensor([[0, 1], [0, 3]])  # table rows 0 and 4, then 0 again and 6
    lam = 0.25
    square = {r: float(v[r] @ v[r]) for r in (0, 4, 6)}
    by_hand = lam * (2 * square[0] + square[4] + square[6]) / 2
    _, e = model.logits(x)
    assert float(embedding_penalty(e, lam)) == pytest.approx(by_hand, rel=1e-12)
    label = torch.tensor([1.0, 0.0], dtype=torch.float64)
    with_penalty, without = model.objective(x, label, lam), model.objective(x, label)
    assert float(with_penalty - without) == pytest.approx(by_hand, rel=1e-9)
    v[5] += 3.0  # a row the batch does not look up
    assert torch.equal(model.objective(x, label, lam), with_penalty)


# Indices and table sizes.


def test_an_index_past_its_field_is_refused() -> None:
    model = DeepFM([3, 4], 2, [4], 0.0)
    with pytest.raises(IndexError, match="field 0: indices 0 to 3; its table has 3 rows"):
        model(torch.tensor([[3, 0]]))  # would read field 1's row 0
    with pytest.raises(IndexError, match="field 1"):
        one_hot(np.array([[0, 4]]), [3, 4])
    with pytest.raises(IndexError, match="field 0"):
        one_hot(np.array([[3, 0], [0, 1]]), [3, 4])
    with pytest.raises(IndexError, match="field 1: indices -1"):
        check_indices(np.array([[0, -1]]), [3, 4])
    with pytest.raises(IndexError, match="shape"):
        check_indices(np.array([[0, 1, 2]]), [3, 4])
    check_indices(np.array([[2, 3], [0, 0]]), [3, 4])
    assert model.eval()(torch.tensor([[2, 3]])).shape == (1,)


# LR (METHODS 5.2).


def test_one_hot_has_one_column_per_table_row() -> None:
    x = batch(50).numpy()
    matrix = one_hot(x, SIZES)
    assert matrix.shape == (50, sum(SIZES))
    assert matrix.indices.tolist() == (x + OFFSETS).ravel().tolist()
    assert (np.diff(matrix.indptr) == 11).all() and (matrix.data == 1.0).all()


def test_lr_predicts_the_sigmoid_of_the_intercept_plus_the_rows_coefficients() -> None:
    x = batch(3_000).numpy()
    rng = np.random.default_rng(0)
    y = (rng.random(3_000) < 0.05 + 0.2 * (x[:, 0] == 1)).astype(np.int8)
    model, fit = fit_lr(x, y, SIZES, 1.0)
    assert fit["n_iter"] > 0 and isinstance(fit["warnings"], list)
    with torch.no_grad():
        p = model(torch.from_numpy(x))
    assert p.dtype == torch.float32
    coef, intercept = model.coef.tolist(), float(model.intercept)
    by_hand = [
        sigmoid(intercept + sum(coef[v + o] for v, o in zip(row, OFFSETS, strict=True)))
        for row in x[:20]
    ]
    np.testing.assert_allclose(p[:20].numpy(), np.array(by_hand, dtype=np.float32), rtol=1e-6)
    sparse = expit(one_hot(x, SIZES) @ model.coef.numpy() + intercept).astype(np.float32)
    np.testing.assert_allclose(p.numpy(), sparse, rtol=1e-6)
    assert model.coef.dtype == torch.float64


@pytest.mark.parametrize("c", [0.01, 100.0])
def test_lr_is_scikit_learns_fit_at_the_same_c(c: float) -> None:
    x = batch(2_000, seed=4).numpy()
    rng = np.random.default_rng(1)
    y = (rng.random(2_000) < 0.05 + 0.3 * (x[:, 1] == 2)).astype(np.int8)
    model, _ = fit_lr(x, y, SIZES, c)
    reference = LogisticRegression(solver="lbfgs", l1_ratio=0, C=c, max_iter=1_000)
    reference.fit(one_hot(x, SIZES), y)
    expected = reference.predict_proba(one_hot(x, SIZES))[:, 1].astype(np.float32)
    with torch.no_grad():
        found = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(found, expected, rtol=1e-6)


# Files and the serving export (METHODS 11).


def models() -> list[DeepFM | ESMM | LR]:
    torch.manual_seed(0)
    lr = LR(SIZES)
    with torch.no_grad():
        lr.coef.normal_()
    return [DeepFM(SIZES, 4, [8], 0.2), ESMM(SIZES, 4, [8], 0.2), lr]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_load_returns_the_saved_model_and_saving_gives_equal_bytes(
    index: int, tmp_path: Path
) -> None:
    model = models()[index].eval()
    save(model, tmp_path / "a.pt")
    save(model, tmp_path / "b.pt")
    assert (tmp_path / "a.pt").read_bytes() == (tmp_path / "b.pt").read_bytes()
    state = torch.random.get_rng_state()
    loaded = load(tmp_path / "a.pt")
    assert torch.equal(torch.random.get_rng_state(), state)
    assert type(loaded) is type(model) and not loaded.training
    x = batch(32)
    with torch.no_grad():
        assert all(
            torch.equal(a, b) for a, b in zip(outputs(loaded, x), outputs(model, x), strict=True)
        )


@pytest.mark.parametrize("network", NETWORKS)
def test_the_onnx_export_matches_torch_within_1e_5(
    network: type[DeepFM | ESMM], tmp_path: Path
) -> None:
    torch.manual_seed(0)
    model = network(SIZES, 4, [16, 8], 0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)  # spread the probabilities away from 0.5
    export_onnx(model, tmp_path / "model.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(tmp_path / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    names = ["pctr", "pcvr", "pctcvr"] if network is ESMM else ["p"]
    assert [o.name for o in session.get_outputs()] == names
    model.eval()
    for n in (1_000, 7, 1):
        x = batch(n, seed=n)
        with torch.no_grad():
            expected = outputs(model, x)
        found = session.run(None, {"x": x.numpy()})
        for e, f in zip(expected, found, strict=True):
            assert f.dtype == np.float32 and f.shape == (n,)
            assert float(np.abs(f - e.numpy()).max()) <= 1e-5


def test_the_lr_export_keeps_float64_and_matches_torch_within_1e_5(tmp_path: Path) -> None:
    torch.manual_seed(0)
    lr = LR(SIZES)
    with torch.no_grad():
        lr.coef.normal_(0, 0.5)
        lr.intercept.fill_(-2.0)
    export_onnx(lr, tmp_path / "lr.onnx")
    graph = onnx.load(str(tmp_path / "lr.onnx")).graph
    doubles = {i.name for i in graph.initializer if i.data_type == onnx.TensorProto.DOUBLE}
    assert len(doubles) == 2  # coefficients and intercept
    *_, sigmoid, cast = graph.node
    assert (sigmoid.op_type, cast.op_type) == ("Sigmoid", "Cast")
    assert cast.attribute[0].i == onnx.TensorProto.FLOAT
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(tmp_path / "lr.onnx"), options, providers=["CPUExecutionProvider"]
    )
    assert [o.name for o in session.get_outputs()] == ["p"]
    for n in (1_000, 7, 1):
        x = batch(n, seed=n)
        with torch.no_grad():
            expected = lr(x).numpy()
        (found,) = session.run(None, {"x": x.numpy()})
        assert found.dtype == np.float32 and found.shape == (n,)
        assert float(np.abs(found - expected).max()) <= 1e-5


@pytest.mark.parametrize("index", [0, 1, 2])
def test_the_export_keeps_no_shape_entry_for_a_weight(index: int, tmp_path: Path) -> None:
    export_onnx(models()[index].eval(), tmp_path / "model.onnx")
    graph = onnx.load(str(tmp_path / "model.onnx")).graph
    weights = {i.name for i in graph.initializer}
    assert weights and graph.value_info
    assert not weights & {v.name for v in graph.value_info}


def test_the_onnx_bytes_depend_only_on_the_weights(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = ESMM(SIZES, 4, [16, 8], 0.2)
    save(model, tmp_path / "model.pt")
    reloaded = load(tmp_path / "model.pt")
    first, second = tmp_path / "a" / "one.onnx", tmp_path / "b" / "two.onnx"
    for path, exported in ((first, model), (second, reloaded)):
        path.parent.mkdir()
        export_onnx(exported, path)  # type: ignore[arg-type]
        assert [p.name for p in path.parent.iterdir()] == [path.name]  # no external data
    data = first.read_bytes()
    assert hashlib.sha256(data).digest() == hashlib.sha256(second.read_bytes()).digest()
    assert b"models.py" not in data and str(tmp_path).encode() not in data
    with torch.no_grad():
        model.v.weight[0, 0] += 1.0
    export_onnx(model, tmp_path / "changed.onnx")
    assert (tmp_path / "changed.onnx").read_bytes() != data
