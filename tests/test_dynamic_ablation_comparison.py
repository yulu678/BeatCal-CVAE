import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "dynamic_comparison", Path(__file__).parents[1] / "scripts/compare_beatcal_dynamic_ablation.py",
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def _config(seed, full):
    return dict(seed=seed, model=dict(rhythm_mode="beatwise_rpeak_offset_calibrated_integrated"),
                data=dict(target_fs=250., duration_seconds=1., amplitude_scale_mv=5.),
                train=dict(epochs=30, learning_rate=5e-5), generation=dict(batch_size=32),
                loss={"waveform_l1": 1., **{name: .1 if full else 0. for name in comparison.DYNAMIC}})


def _pair(root, seed=42):
    directories = [root / "full/rpeak_offset_full" / f"seed_{seed}",
                   root / "ablated/rpeak_offset_no_dynamic_loss" / f"seed_{seed}"]
    for directory, full in zip(directories, (True, False)):
        directory.mkdir(parents=True)
        (directory / "best.pt").write_bytes(b"test fixture: no checkpoint loading")
        (directory / "effective_config.yaml").write_text(yaml.safe_dump(_config(seed, full)))
        (directory / "training_complete.json").write_text(json.dumps(dict(completed=True)))
        np.savez(directory / "generated_afdb_matched.npz", signals=np.zeros((8, 250)),
                 conditions_physical=np.ones((8, 5)), fs=250., amplitude_scale_mv=5.,
                 z_morph=np.ones((8, 2)), z_rhythm=np.ones((8, 2)))
    return directories


def _rhythm(distance):
    return dict(num_real=8, num_generated=8,
                standardized_rhythm_density=1.0 / distance,
                standardized_rhythm_coverage=1.0 / distance,
                distributions={name: dict(real_mean=1., real_std=.2, wasserstein=distance)
                               for name in ("mean_hr", "rr_cv", "sdnn_ms", "rmssd_ms", "pnn50",
                                            "rr_lag1", "rr_sample_entropy", "pooled_rr", "pooled_delta_rr")})


def _records():
    return [dict(model=model, seed=seed, **{k: value for k in comparison.METRICS})
            for seed, delta in ((42, .1), (123, .2), (2026, .3))
            for model, value in (("BeatCal-CVAE", 1.+delta), ("No dynamic loss", 1.))]


def test_pairing_uses_seed_keys_and_preserves_delta_direction():
    records = _records()[::-1]
    _, differences, paired = comparison.summarize(records, [42, 123, 2026])
    row = next(r for r in paired if r["metric"] == "quality/controllability/mean_hr/mae")
    assert row["n"] == 3
    assert row["mean"] == pytest.approx(.2)
    assert row["std"] == pytest.approx(.1)
    assert row["improved_seeds"] == 0
    density = next(r for r in paired if r["metric"] == "quality/density")
    assert density["improved_seeds"] == 3
    assert row["ci95_low"] < 0 < row["ci95_high"]
    assert len(differences) == 3 * len(comparison.METRICS)


@pytest.mark.parametrize("change", ["missing", "duplicate", "nonfinite"])
def test_incomplete_or_nonfinite_comparisons_are_not_silently_averaged(change):
    records = _records()
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records.append(dict(records[0]))
    else:
        records[0][next(iter(comparison.METRICS))] = float("nan")
    with pytest.raises(ValueError):
        comparison.summarize(records, [42, 123, 2026])


def test_control_must_have_dynamic_losses_disabled_and_same_architecture(tmp_path):
    full, ablated = _pair(tmp_path)
    config = comparison.validate_config_pair(full, ablated, 42)
    assert comparison.validate_archive_pair(full / "generated_afdb_matched.npz",
                                           ablated / "generated_afdb_matched.npz", 8, config)["z_morph"]
    config_path = ablated / "effective_config.yaml"
    bad = _config(42, False)
    bad["loss"]["rhythm_lag1"] = .2
    config_path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="loss setting"):
        comparison.validate_config_pair(full, ablated, 42)
    bad = _config(42, False)
    bad["model"]["hidden_dim"] = 1
    config_path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="model settings"):
        comparison.validate_config_pair(full, ablated, 42)


def test_different_condition_inputs_are_rejected(tmp_path):
    full, ablated = _pair(tmp_path)
    np.savez(ablated / "generated_afdb_matched.npz", signals=np.zeros((8, 250)),
             conditions_physical=np.zeros((8, 5)), fs=250., amplitude_scale_mv=5.)
    with pytest.raises(ValueError, match="Condition inputs"):
        comparison.validate_archive_pair(full / "generated_afdb_matched.npz",
                                        ablated / "generated_afdb_matched.npz", 8, _config(42, True))


def test_different_real_reference_is_rejected():
    full, ablated = _rhythm(1.), _rhythm(2.)
    comparison.check_real_reference(full, ablated)
    ablated["distributions"]["rmssd_ms"]["real_mean"] += .1
    with pytest.raises(ValueError, match="Real reference"):
        comparison.check_real_reference(full, ablated)


def test_orchestration_preserves_sources_and_writes_paired_three_seed_results(tmp_path, monkeypatch):
    for seed in (42, 123, 2026):
        _pair(tmp_path, seed)
    (tmp_path / "afdb/external").mkdir(parents=True)
    np.save(tmp_path / "afdb/external/signals.npy", np.zeros((12, 250)))
    for name in ("src/af_pinn_gen/data/signal_features.py", "src/af_pinn_gen/evaluate.py",
                 "scripts/analyze_rhythm_coverage.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture for code provenance hashing\n")
    # Import the actual corrected implementation before staging fixture paths.
    from af_pinn_gen.data.signal_features import RHYTHM_TARGET_VERSION
    assert RHYTHM_TARGET_VERSION == 2
    sources = {p: comparison.sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    called = []

    def run(command, cwd, env, check):
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert check
        called.append(command)
        source = command[command.index("--generated")+1]
        distance = 1. if "rpeak_offset_full" in source else 2.
        if "af_pinn_gen.evaluate" in command:
            path = Path(command[command.index("--output")+1])
            quality = dict(num_real=8, num_generated=8, mmd_rbf_features=distance,
                           frechet_features=distance, density=1/distance, coverage=1/distance,
                           controllability={name: dict(mae=distance)
                                            for name in ("mean_hr", "rr_cv", "fwave_hz")})
            path.write_text(json.dumps(quality))
        else:
            path = Path(command[command.index("--output-dir")+1])
            path.mkdir(parents=True)
            (path / "rhythm_coverage.json").write_text(json.dumps(_rhythm(distance)))

    monkeypatch.setattr(comparison.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", [str(comparison.__file__), "--project-root", str(tmp_path),
        "--full-root", "full", "--ablated-root", "ablated", "--afdb-root", "afdb",
        "--output-root", "comparison", "--num-samples", "8"])
    comparison.main()
    assert len(called) == 12
    assert all(comparison.sha256(path) == digest for path, digest in sources.items())
    result = json.loads((tmp_path / "comparison/comparison_complete.json").read_text())
    assert result["completed"] and result["rows"] == 6
    assert result["seeds"] == [42, 123, 2026]
    assert (tmp_path / "comparison/paired_summary.csv").is_file()
