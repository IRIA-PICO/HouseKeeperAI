"""The lookahead travels with the navigation model (so 0.4 m models are never run with 1.0 m)."""

import hashlib
import json
from pathlib import Path

import pytest

from housekeeper.envs.controllers import PolicyController
from housekeeper.rl.nav_model import load_nav_controller, resolve_lookahead

MODELS = ["models/nav/dagger_s2_r4", "models/nav/dagger_ppo_s2"]
LEGACY = "models/nav/curr_s3/final_model.zip"


def test_policy_controller_lookahead_is_configurable():
    assert PolicyController(lambda o: [0, 0]).lookahead == 1.0   # unchanged default
    assert PolicyController(lambda o: [0, 0], lookahead=0.4).lookahead == 0.4
    assert PolicyController.lookahead == 1.0                      # the class default is not modified


@pytest.mark.parametrize("folder", MODELS)
def test_shared_models_declare_and_use_lookahead_04(folder):
    model = Path(folder) / "final_model.zip"
    if not model.exists():
        pytest.skip("shared model not present")
    config = json.loads((Path(folder) / "controller.json").read_text(encoding="utf-8"))
    assert (config["observation_dim"], config["action_dim"], config["lookahead"]) == (24, 2, 0.4)
    assert config["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    controller = load_nav_controller(model)
    assert controller.lookahead == 0.4
    assert controller.velocity is not None


def test_explicit_lookahead_overrides_and_warns(capsys):
    model = Path(MODELS[0]) / "final_model.zip"
    if not model.exists():
        pytest.skip("shared model not present")
    assert resolve_lookahead(model, 1.0) == 1.0
    assert "WARNING" in capsys.readouterr().err
    assert resolve_lookahead(model, 0.4) == 0.4
    assert capsys.readouterr().err == ""


def test_model_without_controller_json_keeps_legacy_lookahead(capsys):
    if not Path(LEGACY).exists():
        pytest.skip("legacy model not present")
    assert resolve_lookahead(LEGACY) == 1.0
    assert "legacy" in capsys.readouterr().err
