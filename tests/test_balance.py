import copy

import numpy as np
import pandas as pd
import pytest
import torch

from algoselect.balance import DEFAULT_PROTOCOL, BalanceRun, feature_projectors, scaling, total_steps, train_arm
from algoselect.balance_analysis import analyze, report, run_table, two_sided_p
from algoselect.groups import make_group
from algoselect.multisplit import load_protocol


@pytest.fixture
def small():
    protocol, _ = load_protocol(DEFAULT_PROTOCOL)
    p = copy.deepcopy(protocol)
    p["design"]["split_seeds"] = [400000, 400001]
    p["design"]["init_seeds"] = [4000, 4001]
    p["training"].update(d_embed=16, d_hidden=8, steps=30, change_step=10, log_every=5, snapshot_every=10, save_every=10)
    p["measures"]["check_step"] = 20
    return p


def test_protocol_design():
    p, _ = load_protocol(DEFAULT_PROTOCOL)
    assert len(p["design"]["split_seeds"]) == 16 and len(p["design"]["init_seeds"]) == 8
    assert p["design"]["arms"]["none"]["rho3"] == p["design"]["arms"]["none"]["linear"] == 1
    assert total_steps(p) == 2 * (10_000 + 6 * 240_000)


@pytest.mark.parametrize("name", ["H27", "M27"])
def test_projectors_and_scaling(name):
    g = make_group(name)
    rho3, linear = feature_projectors(g)
    assert round(np.trace(rho3)) == 18 and round(np.trace(linear)) == 8
    np.testing.assert_allclose(rho3 @ rho3, rho3, atol=1e-9)
    np.testing.assert_allclose(rho3 @ linear, 0, atol=1e-9)
    np.testing.assert_allclose(scaling(g, 2, 0.5) @ scaling(g, 0.5, 2), np.eye(27), atol=1e-9)
    labels = np.array(g.center_quotient_labels())
    in_coset = (labels[:, None] == labels[None]) / 3
    np.testing.assert_allclose(linear + 1 / 27, in_coset, atol=1e-9)  # linear features are constant on cosets


@pytest.mark.parametrize("arm", ["none", "rho3_up", "rho3_down", "linear_up", "linear_down", "both_up"])
def test_change_keeps_outputs_and_restarts_optimizer(small, arm):
    run = BalanceRun("H27", arm, small, "x", "cpu")
    for _ in range(10):
        run.step()
    before = run.logits().detach()
    run.apply_change()
    torch.testing.assert_close(run.logits().detach(), before, atol=1e-4, rtol=1e-4)
    assert not run.opt.state


def test_arms_share_a_start_then_diverge(small, tmp_path):
    paths = {a: train_arm("H27", a, small, "x", tmp_path, verbose=False) for a in ("none", "rho3_up")}
    with np.load(paths["none"]) as a, np.load(paths["rho3_up"]) as b:
        before = a["step"] <= 10
        np.testing.assert_array_equal(a["test_loss"][before], b["test_loss"][before])
        assert not np.allclose(a["test_loss"][-1], b["test_loss"][-1])


@pytest.mark.parametrize("stop", [10, 20])
def test_resumed_arm_equals_uninterrupted_arm(small, tmp_path, stop):
    whole = train_arm("M27", "rho3_up", small, "x", tmp_path / "a", verbose=False)
    train_arm("M27", "rho3_up", small, "x", tmp_path / "b", steps=stop, verbose=False)
    resumed = train_arm("M27", "rho3_up", small, "x", tmp_path / "b", verbose=False)
    with np.load(whole) as a, np.load(resumed) as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_unfinished_shared_run_is_refused(small):
    shared = BalanceRun("H27", "none", small, "x", "cpu")
    shared.step()
    with pytest.raises(ValueError):
        BalanceRun("H27", "rho3_up", small, "x", "cpu").branch_from(shared.state())


def test_run_table_reads_a_finished_arm(small, tmp_path):
    table = run_table(train_arm("H27", "both_up", small, "x", tmp_path, verbose=False), small, "x")
    assert len(table) == 4 and set(table["arm"]) == {"both_up"}


def test_two_sided_p():
    assert two_sided_p([1.0] * 16) == pytest.approx(2 ** -15)
    assert two_sided_p([-1.0] * 16) == pytest.approx(2 ** -15)
    assert two_sided_p([0.0] * 16) == 1.0


def fake_runs(protocol, successes):
    rows = []
    for g in protocol["design"]["groups"]:
        for a in protocol["design"]["arms"]:
            for s in protocol["design"]["split_seeds"]:
                for i, init in enumerate(protocol["design"]["init_seeds"]):
                    rows.append({"group": g, "arm": a, "split": s, "init": init, "success": float(i < successes[a]),
                                 "quotient_at_check": 0.7 if a == "rho3_up" else 0.95,
                                 "final_exact": 0.3, "final_quotient": 0.9})
    return pd.DataFrame(rows)


def test_verdicts():
    p, digest = load_protocol(DEFAULT_PROTOCOL)
    effect = {"none": 2, "rho3_up": 6, "linear_down": 5, "rho3_down": 0, "linear_up": 1, "both_up": 3}
    t = analyze(fake_runs(p, effect), p)["tests"]
    assert t["C1"]["H27 rho3_up"]["result"] == "RAISED" and t["C1"]["M27 rho3_down"]["result"] == "LOWERED"
    assert t["C2"]["result"] == "PASS" and t["C3"] == {"H27": "SUPPORTED", "M27": "SUPPORTED"}
    # overall scale works as well as rho3, so balance is not the explanation
    assert analyze(fake_runs(p, {**effect, "both_up": 6}), p)["tests"]["C3"]["H27"] == "NOT SUPPORTED"
    flat = analyze(fake_runs(p, dict.fromkeys(effect, 2)), p)
    assert {v["result"] for v in flat["tests"]["C1"].values()} == {"NO CHANGE DETECTED"}
    assert flat["tests"]["C3"]["H27"].startswith("NOT TESTED")
    assert "NO CHANGE DETECTED" in report(flat, p, digest)
    runs = fake_runs(p, effect)
    partial = analyze(runs[~((runs["group"] == "M27") & (runs["arm"] == "rho3_down"))], p)
    assert partial["tests"]["C1"] == {"result": "INCOMPLETE"}
    assert "INCOMPLETE" in report(partial, p, digest)
