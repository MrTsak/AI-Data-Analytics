"""The frozen configuration (config/pipeline.json) against the experiment record. No dataset needed."""
import copy
import json
import shutil

import pytest

from analysis import config as config_module
from analysis.config import FrozenConfigError, load_config, verify_model_config
from analysis.models import make_gam, make_historical_rf, make_lr, make_rf
from tests.conftest import ROOT


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


def test_configuration_matches_the_frozen_record(cfg):
    verify_model_config(cfg)
    frozen = json.loads((ROOT / cfg["experiment"]["folder"] / "results" / "frozen_candidates.json").read_text())
    assert frozen["candidates"]["rf_opt"]["config"] == {"max_features": 1.0, "min_samples_leaf": 40, "max_depth": 10}
    assert frozen["candidates"]["gam_ramp"]["config"] == {"lam": 1e-05}
    assert frozen["candidates"]["lr_prod"]["config"] == {"C": 0.1}


def test_record_hash_files_agree_with_the_configuration(cfg):
    results = ROOT / cfg["experiment"]["folder"] / "results"
    assert (results / "frozen_candidates.sha256").read_text().split()[0] == cfg["experiment"]["frozen_candidates_sha256"]
    assert (results / "selection_rules.sha256").read_text().split()[0] == cfg["experiment"]["selection_rules_sha256"]


def test_estimators_use_exactly_the_configured_settings(cfg):
    rf = make_rf(cfg).get_params()
    assert {k: rf[k] for k in cfg["models"]["rf"]["params"]} == {
        "n_estimators": 150, "max_features": 1.0, "min_samples_leaf": 40, "max_depth": 10,
        "min_samples_split": 8, "random_state": 42, "n_jobs": -1}
    # Every other setting stays at scikit-learn's default, as in the experiment.
    from sklearn.ensemble import RandomForestClassifier
    defaults = RandomForestClassifier().get_params()
    assert {k: v for k, v in rf.items() if k not in cfg["models"]["rf"]["params"]} == \
        {k: v for k, v in defaults.items() if k not in cfg["models"]["rf"]["params"]}
    lr = make_lr(cfg).named_steps["clf"].get_params()
    assert (lr["C"], lr["max_iter"], lr["random_state"]) == (0.1, 1000, 42)
    gam = make_gam(cfg)
    assert (gam.lam, gam.maxiter, gam.ftol, gam.gtol) == (1e-5, 5000, 1e-12, 1e-8)
    old = make_historical_rf(cfg).get_params()
    assert (old["max_depth"], old["min_samples_split"], old["max_features"]) == (7, 8, "sqrt")


@pytest.mark.parametrize("path, value", [
    (("rf", "max_features"), 0.5), (("rf", "min_samples_leaf"), 20), (("rf", "max_depth"), 7),
    (("rf", "n_estimators"), 300), (("rf", "random_state"), 0), (("gam", "lam"), 1e-4), (("lr", "C"), 1.0),
])
def test_any_change_to_a_model_setting_is_refused(cfg, path, value):
    cfg["models"][path[0]]["params"][path[1]] = value
    with pytest.raises(FrozenConfigError):
        verify_model_config(cfg)


def test_an_unrecorded_forest_setting_is_refused(cfg):
    cfg["models"]["rf"]["params"]["class_weight"] = "balanced"
    with pytest.raises(FrozenConfigError):
        verify_model_config(cfg)


def test_a_changed_record_file_is_refused(cfg, tmp_path, monkeypatch):
    folder = tmp_path / "exp"
    shutil.copytree(ROOT / cfg["experiment"]["folder"] / "results", folder / "results")
    path = folder / "results" / "frozen_candidates.json"
    data = json.loads(path.read_text())
    data["candidates"]["rf_opt"]["config"]["max_depth"] = 12
    path.write_text(json.dumps(data, indent=1))
    monkeypatch.setattr(config_module, "experiment_dir", lambda c: folder)
    with pytest.raises(FrozenConfigError, match="changed after the candidates were frozen"):
        verify_model_config(cfg)
