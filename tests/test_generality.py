import copy
import json

import numpy as np
import pandas as pd
import pytest

from algoselect import generality_analysis
from algoselect.generality import DEFAULT_PROTOCOL, cell_protocol, train_cell
from algoselect.generality_analysis import analyze, report
from algoselect.multisplit import Run, load_protocol, train_group


@pytest.fixture
def small():
    p = copy.deepcopy(load_protocol(DEFAULT_PROTOCOL)[0])
    p["design"].update(split_seeds=[500000, 500001], init_seeds=[6000, 6001])
    p["design"]["conditions"]["width_64"]["d_hidden"] = 4
    p["design"]["conditions"]["width_256"]["d_hidden"] = 16
    p["training"].update(d_embed=16, d_hidden=8, steps={"H27": 20, "M27": 20, "Z9xZ3": 10},
                         log_every=5, snapshot_every=10, save_every=10)
    return p


def test_conditions_change_one_setting_from_the_multisplit_experiment():
    p, _ = load_protocol(DEFAULT_PROTOCOL)
    main, _ = load_protocol()
    ignored = {"steps", "snapshot_every", "save_every"}
    base = {k: v for k, v in main["training"].items() if k not in ignored}
    for c in p["design"]["conditions"]:
        cell = cell_protocol(p, c, "H27")["training"]
        assert cell["steps"] == main["training"]["steps"]
        assert sum(cell[k] != v for k, v in base.items()) == 1
    assert not set(p["design"]["split_seeds"]) & set(main["design"]["split_seeds"])
    assert not set(p["design"]["init_seeds"]) & set(main["design"]["init_seeds"])


def test_settings_reach_the_model(small):
    shapes = {c: Run("H27", cell_protocol(small, c, "H27"), "x", "cpu") for c in small["design"]["conditions"]}
    assert shapes["width_64"].model.w_u.shape != shapes["width_256"].model.w_u.shape
    assert int(shapes["fraction_60"].train_mask[0].sum()) == round(0.6 * 729)
    assert int(shapes["fraction_80"].train_mask[0].sum()) == round(0.8 * 729)


def test_unknown_setting_is_refused(small):
    small["design"]["conditions"]["width_64"]["hidden"] = 3
    with pytest.raises(ValueError):
        cell_protocol(small, "width_64", "H27")


def test_horizon_depends_on_group_and_conditions_are_not_mixed(small, tmp_path):
    for g, last in (("H27", 20), ("Z9xZ3", 10)):
        with np.load(train_cell(g, "width_64", small, "x", tmp_path, verbose=False)) as f:
            assert f["step"][-1] == last
    with pytest.raises(ValueError):  # saved progress from another condition
        train_group("H27", cell_protocol(small, "fraction_60", "H27"), "x", tmp_path / "width_64", verbose=False)


def fake_runs(protocol, lead_of):
    d = protocol["design"]
    return pd.DataFrame([
        {"condition": c, "group": g, "split": s, "init": i, "quotient_step": 3000,
         "specific_lead": lead_of(c, g, k), "reached_exact": g == "Z9xZ3" or i % 2 == 0, "reached_quotient_90": True,
         "final_exact": 0.3, "final_quotient": 0.97}
        for c in d["conditions"] for g in d["groups"]
        for k, s in enumerate(d["split_seeds"]) for i in d["init_seeds"]])


def test_verdicts():
    p, digest = load_protocol(DEFAULT_PROTOCOL)

    def leads(c, g, k):
        if g == "Z9xZ3":
            return 6000 if c == "fraction_60" and k < 2 else 200
        if c == "width_64" and g == "M27":
            return 100 if k < 2 else 200_000  # 6 of 8 splits: fails
        if c == "width_256" and g == "H27":
            return 100 if k < 1 else 200_000  # 7 of 8 splits: passes
        return 200_000

    runs = fake_runs(p, leads)
    v = analyze(runs, p)["verdicts"]
    assert {c: (x["G1"]["verdict"], x["G2"]["verdict"], x["holds"]) for c, x in v.items()} == {
        "width_64": ("FAIL", "PASS", "NO"), "width_256": ("PASS", "PASS", "YES"),
        "fraction_60": ("PASS", "FAIL", "NO"), "fraction_80": ("PASS", "PASS", "YES")}
    partial = analyze(runs[~((runs["condition"] == "width_256") & (runs["group"] == "Z9xZ3"))], p)
    assert partial["verdicts"]["width_256"]["holds"] == "INCOMPLETE"
    assert "not run: Z9xZ3" in report(partial, p, digest)


def test_control_that_never_learns_fails():
    p, _ = load_protocol(DEFAULT_PROTOCOL)
    runs = fake_runs(p, lambda c, g, k: 0 if g == "Z9xZ3" else 200_000)
    runs.loc[(runs["group"] == "Z9xZ3") & (runs["condition"] == "width_64"), "reached_exact"] = False
    v = analyze(runs, p)["verdicts"]
    assert v["width_64"]["G2"]["verdict"] == "FAIL" and v["width_256"]["G2"]["verdict"] == "PASS"


def test_analysis_runs_on_finished_cells_only(small, tmp_path, monkeypatch, capsys):
    path = tmp_path / "small.json"
    path.write_text(json.dumps(small))
    protocol, digest = load_protocol(path)
    out = tmp_path / "out"
    train_cell("H27", "width_64", protocol, digest, out, verbose=False)
    train_cell("M27", "width_64", protocol, digest, out, steps=10, verbose=False)
    monkeypatch.setattr("sys.argv", ["analysis", "--protocol", str(path), "--results-dir", str(out)])
    generality_analysis.main()
    assert "Skipping width_64 M27" in capsys.readouterr().out
    assert set(pd.read_csv(out / "runs.csv")["group"]) == {"H27"}
    assert (out / "curves.png").exists()
