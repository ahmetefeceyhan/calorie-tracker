"""Dart `policyReward` / `logError` (app/lib/m5_agent/state_machine.dart) ile Python `reward()` aynı sayıyı vermeli.

Aynı değerler app/test/m5_agent/state_machine_test.dart'ta da yazılı.
"""

import math
from pathlib import Path

import pytest
import yaml

from kalori.m4_policy.bandit import reward
from kalori.m4_policy.past_corrections import past_corrections

M4_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "m4.yaml"


def test_reward_matches_dart():
    assert reward(2, 7.5, -0.2, True) == pytest.approx(-1.375, abs=1e-12)
    assert reward(1, 3.0, 0.0, False) == pytest.approx(-0.08, abs=1e-12)
    assert math.log(300) - math.log(250) == pytest.approx(0.1823215567939546, abs=1e-12)


def test_dart_weights_match_config():
    cfg = yaml.safe_load(M4_CONFIG.read_text())
    w = cfg["reward"]
    assert w == {"w_taps": 0.05, "w_seconds": 0.01, "w_log_err": 1.0, "w_class_corr": 1.0}
    r = cfg["rules"]
    assert (r["quick_log_log_std"], r["wide_log_std"]) == (0.10, 0.35)  # StateMachineAgent.gramStep


def test_past_corrections_matches_dart():
    """app/test/m5_agent/policy_context_test.dart ile aynı senaryolar."""
    cfg = yaml.safe_load(M4_CONFIG.read_text())["past_corrections"]
    assert cfg == {"window": 20, "m": 5, "p0": 0.2}  # Dart PastCorrections sabitleri
    assert past_corrections([], 3) == pytest.approx(0.2)
    meals = [
        {"top1_class_id": 3, "class_corrected": True},
        {"top1_class_id": 3, "class_corrected": False},
        {"top1_class_id": 7, "class_corrected": True},
        {"top1_class_id": 3, "class_corrected": True},
        {"class_corrected": True},
    ]
    assert past_corrections(meals, 3, **cfg) == pytest.approx(0.375)
    assert past_corrections(meals, 7, **cfg) == pytest.approx(2 / 6)
    many = [{"top1_class_id": 3, "class_corrected": i < 5} for i in range(25)]
    assert past_corrections(many, 3, **cfg) == pytest.approx(0.04)
