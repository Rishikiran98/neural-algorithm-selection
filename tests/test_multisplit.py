import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from algoselect import multisplit_analysis
from algoselect.groups import make_group
from algoselect.multisplit import (
    Run, load_protocol, order3_subgroups, quotient_partitions, random_partitions, train_group,
)
from algoselect.multisplit_analysis import analyze, crossing_steps, holm, report, run_table, sign_flip_p
from algoselect.train import train_phase_minus_one


@pytest.fixture
def small():
    protocol, _ = load_protocol()
    p = copy.deepcopy(protocol)
    p["design"]["split_seeds"] = [300000, 300001]
    p["design"]["init_seeds"] = [2000, 2001]
    p["training"].update(d_embed=16, d_hidden=8, steps=20, log_every=5, snapshot_every=10, save_every=10)
    return p


def test_protocol_matches_recorded_hash_and_design():
    p, _ = load_protocol()
    d = p["design"]
    assert len(d["split_seeds"]) == 16 and len(d["init_seeds"]) == 8
    assert sorted(d["nonabelian"] + d["abelian"]) == sorted(d["groups"])


def test_edited_protocol_is_refused(tmp_path):
    (tmp_path / "p.json").write_text("{}")
    (tmp_path / "p.sha256").write_text("0" * 64 + "  p.json")
    with pytest.raises(ValueError):
        load_protocol(tmp_path / "p.json")


@pytest.mark.parametrize("name,max_order,n_subgroups", [("Z27", 27, 1), ("Z9xZ3", 9, 4), ("Z3xZ3xZ3", 3, 13)])
def test_abelian_groups(name, max_order, n_subgroups):
    g = make_group(name)
    assert g.order == 27 and len(g.center()) == 27
    assert max(g.element_order(a) for a in g.elements) == max_order
    assert len(order3_subgroups(g)) == n_subgroups


@pytest.mark.parametrize("name", ["H27", "M27", "Z27", "Z9xZ3", "Z3xZ3xZ3"])
def test_quotient_partitions_respect_multiplication(name):
    g = make_group(name)
    for labels in quotient_partitions(g):
        assert sorted(np.bincount(labels)) == [3] * 9
        product = {}
        for a in g.elements:
            for b in g.elements:
                key = labels[g.index[a]], labels[g.index[b]]
                assert product.setdefault(key, labels[g.index[g.mul(a, b)]]) == labels[g.index[g.mul(a, b)]]


def test_random_partitions_are_triples_and_reproducible():
    parts = random_partitions(27, range(20))
    assert parts == random_partitions(27, range(20))
    assert all(sorted(np.bincount(p)) == [3] * 9 for p in parts)


def test_splits_and_inits_are_fully_crossed(small):
    run = Run("H27", small, "x", "cpu")
    assert run.runs == [(300000, 2000), (300000, 2001), (300001, 2000), (300001, 2001)]
    assert torch.equal(run.train_mask[0], run.train_mask[1])
    assert not torch.equal(run.train_mask[0], run.train_mask[2])
    assert torch.equal(run.model.w_u[0], run.model.w_u[2])
    assert not (run.train_mask & run.test_mask).any()


def test_matches_original_trainer(small, tmp_path):
    """Same split and seeds as algoselect.train must give the same numbers."""
    small["design"]["split_seeds"] = [102000]
    path = train_group("H27", small, "x", tmp_path / "new", verbose=False)
    train_phase_minus_one("H27", num_models=2, train_fraction=0.7, d_embed=16, d_hidden=8, steps=20,
                          seed_base=2000, log_every=5, out_dir=tmp_path / "old")
    old = pd.read_csv(next((tmp_path / "old").rglob("*_metrics.csv")))
    old = old[old["step"] > 0].sort_values(["step", "model"])
    with np.load(path) as new:
        np.testing.assert_allclose(new["test_loss"].ravel(), old["test_loss"], rtol=1e-5)
        np.testing.assert_allclose(new["exact"].ravel(), old["test_acc"], atol=1e-6)
        np.testing.assert_allclose(new["quotient"].ravel(), old["test_quotient_acc"], atol=1e-6)


def test_resumed_run_equals_uninterrupted_run(small, tmp_path):
    whole = train_group("M27", small, "x", tmp_path / "a", verbose=False)
    train_group("M27", small, "x", tmp_path / "b", steps=10, verbose=False)
    resumed = train_group("M27", small, "x", tmp_path / "b", verbose=False)
    with np.load(whole) as a, np.load(resumed) as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_progress_from_another_protocol_is_refused(small, tmp_path):
    train_group("H27", small, "x", tmp_path, steps=10, verbose=False)
    with pytest.raises(ValueError):
        train_group("H27", small, "y", tmp_path, verbose=False)


def test_crossing_steps_uses_first_hit_and_horizon():
    values = np.array([[0.1, 0.8, 0.1], [0.9, 0.2, 0.1], [0.7, 0.9, 0.1]])
    assert crossing_steps(np.array([5, 10, 15]), values, 0.8, 15).tolist() == [10, 5, 15]


def test_statistics():
    assert sign_flip_p([1.0] * 16) == pytest.approx(2 ** -16)
    assert sign_flip_p([0.0] * 4) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def fake_runs(protocol, leads):
    return pd.DataFrame([
        {"group": g, "split": s, "init": i, "quotient_step": 5000, "specific_lead": lead + (i - 2003) * 10,
         "reached_exact": i % 2 == 0, "reached_quotient_90": True}
        for g, lead in leads.items()
        for s in protocol["design"]["split_seeds"] for i in protocol["design"]["init_seeds"]])


def test_verdicts():
    p, digest = load_protocol()
    expected = {"H27": 100_000, "M27": 90_000, "Z27": 0, "Z9xZ3": 1000, "Z3xZ3xZ3": 0}
    result = analyze(fake_runs(p, expected), p)
    assert {k: v["verdict"] for k, v in result["predictions"].items()} == {"R1": "PASS", "R2": "PASS", "R3": "PASS"}
    assert "PASS" in report(result, p, digest)
    flipped = analyze(fake_runs(p, {**expected, "M27": 0, "Z9xZ3": 90_000}), p)["predictions"]
    assert {v["verdict"] for v in flipped.values()} == {"FAIL"}
    del expected["Z27"]
    partial = analyze(fake_runs(p, expected), p)["predictions"]
    assert [partial[k]["verdict"] for k in ("R1", "R2", "R3")] == ["PASS", "INCOMPLETE", "INCOMPLETE"]


def test_unfinished_run_is_not_analyzed(small, tmp_path):
    path = train_group("Z27", small, "x", tmp_path, steps=10, verbose=False)
    with pytest.raises(ValueError):
        run_table(path, small, "x")
    path = train_group("Z27", small, "x", tmp_path, verbose=False)
    table = run_table(path, small, "x")
    assert len(table) == 4 and (table["quotient_step"] <= table["random_step"].max()).all()
    assert json.loads(table.to_json())


def test_figure_leaves_out_groups_the_report_skips(small, tmp_path, monkeypatch):
    path = tmp_path / "small.json"
    path.write_text(json.dumps(small))
    protocol, digest = load_protocol(path)
    out = tmp_path / "out"
    train_group("H27", protocol, digest, out, verbose=False)
    train_group("M27", protocol, "another protocol", out, verbose=False)
    train_group("Z27", protocol, digest, out, steps=10, verbose=False)
    plotted = []
    monkeypatch.setattr(multisplit_analysis, "plot_curves", lambda root, groups, *rest: plotted.extend(groups))
    monkeypatch.setattr("sys.argv", ["analysis", "--protocol", str(path), "--results-dir", str(out)])
    multisplit_analysis.main()
    assert plotted == ["H27"]
