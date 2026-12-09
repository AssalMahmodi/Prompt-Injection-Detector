import pytest
from conftest import load_script


def test_critical_training_args_are_never_dropped_silently():
    tc = load_script("train_classifier")
    desired = {"learning_rate": 1e-5, "warmup_steps": 10, "eval_strategy": "epoch", "logging_dir": "x"}
    kept, dropped = tc.filter_training_args(desired, {"learning_rate", "warmup_steps", "eval_strategy"},
                                            critical={"learning_rate", "warmup_steps"})
    assert dropped == {"logging_dir"}                       # non-critical key may be dropped
    with pytest.raises(RuntimeError):                       # critical key may not
        tc.filter_training_args(desired, {"learning_rate", "eval_strategy"},
                                critical={"learning_rate", "warmup_steps"})
