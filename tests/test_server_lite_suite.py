from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("server_lite_suite_tests", PROJECT_ROOT / "scripts/run_server_lite_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def test_overrides_match_the_single_model_child_cli():
    args = suite.parser().parse_args(["--epochs", "3", "--steps-per-epoch", "2"])
    values = suite.desired_settings(args, "cvae")
    assert values["cvae"]["epochs"] == 3
    assert values["cvae"]["steps_per_epoch"] == 2
    assert values["sssd_ecg"]["epochs"] == 500
    assert values["pulse2pulse"]["epochs"] == 200


def test_dry_run_keeps_outputs_separate_and_does_not_create_directories(tmp_path, monkeypatch, capsys):
    root = tmp_path / "outputs_not_created"
    monkeypatch.setattr(sys, "argv", ["suite", "--output-root", str(root), "--seeds", "42",
                                      "--stages", "train", "generate", "evaluate", "rhythm", "tstr",
                                      "--device", "auto", "--dry-run"])
    suite.main()
    text = capsys.readouterr().out
    assert not root.exists()
    assert text.count(" train --model ") == 4
    assert text.count(" generate --model ") == 5
    assert "external_baselines/" not in text and "paper_v5_3" not in text
    tstr_lines = [line for line in text.splitlines() if "run_tstr_multiseed.py" in line]
    assert len(tstr_lines) == 5 and all("--device auto" not in line for line in tstr_lines)


def test_training_completion_matches_settings_data_and_seed(tmp_path):
    args = suite.parser().parse_args(["--data-root", str(tmp_path / "data"), "--epochs", "3"])
    directory = tmp_path / "cvae/seed_42"
    directory.mkdir(parents=True)
    (directory / "best.pt").write_bytes(b"fixture")
    (directory / "latest.pt").write_bytes(b"fixture")
    config = {"seed": 42, "profile": args.profile, "settings": suite.desired_settings(args, "cvae"),
              "data_root": str(args.data_root)}
    (directory / "effective_config.json").write_text(json.dumps(config))
    marker = {"seed": 42, "model": "cvae", "profile": args.profile, "target_epochs": 3,
              "generation_checkpoint": "best.pt"}
    (directory / "training_complete.json").write_text(json.dumps(marker))
    assert suite.completed_training(directory, args, "cvae", 42)
    assert not suite.completed_training(directory, args, "cvae", 123)
    args.epochs = 4
    assert not suite.completed_training(directory, args, "cvae", 42)


def test_archive_cannot_be_skipped_after_checkpoint_changes(tmp_path):
    args = suite.parser().parse_args(["--num-samples", "2"])
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture")
    path = tmp_path / "generated_afdb_matched.npz"
    np.savez(path, signals=np.zeros((2, 2500)), seed=42, profile="server_lite", conditioning="matched")
    assert suite.ready_archive(path, args, "cvae", 42)
    time = path.stat().st_mtime + 10
    os.utime(checkpoint, (time, time))
    assert not suite.ready_archive(path, args, "cvae", 42)


def test_report_is_invalidated_when_generated_archive_is_newer(tmp_path):
    generated = tmp_path / "generated.npz"
    generated.write_bytes(b"fixture")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"num_generated": 2}))
    assert suite.ready_report(report, generated, 2)
    time = report.stat().st_mtime + 10
    os.utime(generated, (time, time))
    assert not suite.ready_report(report, generated, 2)


def test_summary_uses_sample_standard_deviation(tmp_path):
    for seed, value in ((42, 1), (123, 2), (2026, 3)):
        directory = tmp_path / "cvae" / f"seed_{seed}"
        directory.mkdir(parents=True)
        (directory / "afdb_quality.json").write_text(json.dumps({"num_generated": 2000, "score": value}))
    suite.summarize(tmp_path, ["cvae"], [42, 123, 2026])
    with (tmp_path / "summary_mean_std.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    score = next(row for row in rows if row["metric"] == "quality/score")
    assert score["model"] == "cvae_lite" and score["n"] == "3"
    assert float(score["mean"]) == 2 and float(score["std_sample"]) == 1


def test_all_cannot_be_mixed_with_individual_names():
    with pytest.raises(ValueError, match="all"):
        suite.selected_models(["all", "cvae"])


def test_train_prior_evaluation_does_not_overwrite_matched_reports(tmp_path, monkeypatch, capsys):
    root = tmp_path / "outputs_not_created"
    monkeypatch.setattr(sys, "argv", ["suite", "--output-root", str(root), "--seeds", "42",
                                      "--models", "cvae", "--protocol", "train-prior",
                                      "--stages", "generate", "evaluate", "rhythm", "tstr", "--dry-run"])
    suite.main()
    text = capsys.readouterr().out
    assert not root.exists()
    assert "generated_train_prior.npz" in text
    assert text.count(str(root / "train_prior_evaluation")) == 3
