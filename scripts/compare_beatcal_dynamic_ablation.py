"""Re-evaluate saved full/ablated ECGs with one corrected CPU metric protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
DYNAMIC = ("rhythm_rmssd", "rhythm_pnn50", "rhythm_lag1", "rhythm_delta_std")
METRICS = {
    "quality/controllability/mean_hr/mae": ("HR MAE (bpm)", "lower"),
    "quality/controllability/rr_cv/mae": ("RR-CV MAE", "lower"),
    "quality/controllability/fwave_hz/mae": ("f-wave MAE (Hz)", "lower"),
    "quality/mmd_rbf_features": ("Feature MMD", "lower"),
    "quality/frechet_features": ("Frechet feature distance", "lower"),
    "quality/density": ("Feature density", "higher"),
    "quality/coverage": ("Feature coverage", "higher"),
    **{f"rhythm/distributions/{name}/wasserstein": (f"{name} Wasserstein", "lower")
       for name in ("mean_hr", "rr_cv", "sdnn_ms", "rmssd_ms", "pnn50",
                    "rr_lag1", "rr_sample_entropy", "pooled_rr", "pooled_delta_rr")},
    "rhythm/standardized_rhythm_density": ("Rhythm density", "higher"),
    "rhythm/standardized_rhythm_coverage": ("Rhythm coverage", "higher"),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            result[name] = item
    return result


def validate_config_pair(full_dir, ablated_dir, seed):
    configs = []
    for directory in (full_dir, ablated_dir):
        for name in ("best.pt", "effective_config.yaml", "training_complete.json"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing {directory / name}")
        if load_json(directory / "training_complete.json").get("completed") is not True:
            raise ValueError(f"Training is not complete: {directory}")
        config = yaml.safe_load((directory / "effective_config.yaml").read_text(encoding="utf-8"))
        if int(config["seed"]) != seed:
            raise ValueError(f"Seed mismatch: {directory}")
        configs.append(config)
    full, ablated = configs
    for section in ("model", "train", "generation"):
        if full.get(section, {}) != ablated.get(section, {}):
            raise ValueError(f"Full/ablated {section} settings differ for seed {seed}")
    # Protocol bookkeeping can differ; physical/data configuration must agree.
    full_data = {k: v for k, v in full["data"].items() if k != "rhythm_target_version"}
    ablated_data = {k: v for k, v in ablated["data"].items() if k != "rhythm_target_version"}
    if full_data != ablated_data:
        raise ValueError(f"Full/ablated data settings differ for seed {seed}")
    if full["model"].get("rhythm_mode") != "beatwise_rpeak_offset_calibrated_integrated":
        raise ValueError("Expected the formal R-peak-offset BeatCal-CVAE architecture")
    for name in DYNAMIC:
        if float(full["loss"].get(name, 0)) <= 0 or float(ablated["loss"].get(name, 0)) != 0:
            raise ValueError(f"Invalid full/ablated loss setting: {name}, seed {seed}")
    for name in set(full["loss"]) | set(ablated["loss"]):
        if name not in DYNAMIC and full["loss"].get(name) != ablated["loss"].get(name):
            raise ValueError(f"Additional loss difference: {name}, seed {seed}")
    return full


def validate_archive_pair(full_path, ablated_path, number, config):
    expected_length = round(float(config["data"]["target_fs"]) *
                            float(config["data"]["duration_seconds"]))
    latent_match = {}
    with np.load(full_path, allow_pickle=False) as full, np.load(ablated_path, allow_pickle=False) as ablated:
        for label, archive in (("full", full), ("no_dynamic", ablated)):
            signal = archive["signals"]
            if signal.shape != (number, expected_length) or not np.isfinite(signal).all():
                raise ValueError(f"Expected {number} finite windows of length {expected_length}: {label}")
            if float(archive["fs"]) != float(config["data"]["target_fs"]):
                raise ValueError(f"Sampling rate mismatch: {label}")
            if float(archive["amplitude_scale_mv"]) != float(config["data"]["amplitude_scale_mv"]):
                raise ValueError(f"Amplitude scale mismatch: {label}")
            condition = archive["conditions_physical"]
            if condition.shape != (number, 5) or not np.isfinite(condition).all():
                raise ValueError(f"Invalid physical conditions: {label}")
        if not np.allclose(full["conditions_physical"], ablated["conditions_physical"],
                           rtol=1e-6, atol=1e-6):
            raise ValueError("Condition inputs/order differ; regenerate matched samples before comparing")
        for name in ("z_morph", "z_rhythm"):
            latent_match[name] = bool(name in full and name in ablated and
                                      full[name].shape == ablated[name].shape and
                                      np.array_equal(full[name], ablated[name]))
    return latent_match


def check_real_reference(full, ablated):
    if (full["num_real"], full["num_generated"]) != (ablated["num_real"], ablated["num_generated"]):
        raise ValueError("Sample counts differ in evaluated reports")
    if set(full["distributions"]) != set(ablated["distributions"]):
        raise ValueError("Rhythm feature sets differ")
    for name, values in full["distributions"].items():
        for stat in ("real_mean", "real_std"):
            left, right = values.get(stat, float("nan")), ablated["distributions"][name].get(stat, float("nan"))
            if not (math.isfinite(left) and math.isfinite(right) and
                    math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)):
                raise ValueError(f"Real reference differs/is undefined: {name}/{stat}")


def describe(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    half = float(stats.t.ppf(.975, len(values)-1)) * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return dict(n=len(values), mean=mean, std=sd, ci95_low=mean-half, ci95_high=mean+half)


def summarize(records, seeds):
    lookup = {(r["model"], int(r["seed"])): r for r in records}
    expected = {(model, seed) for model in ("BeatCal-CVAE", "No dynamic loss") for seed in seeds}
    if len(lookup) != len(records) or set(lookup) != expected:
        raise ValueError("Missing, duplicate or unexpected model/seed rows")
    summaries, differences, paired = [], [], []
    for key, (label, direction) in METRICS.items():
        full = [float(lookup[("BeatCal-CVAE", seed)][key]) for seed in seeds]
        ablated = [float(lookup[("No dynamic loss", seed)][key]) for seed in seeds]
        if not all(math.isfinite(v) for v in full + ablated):
            raise ValueError(f"Nonfinite comparison metric: {key}")
        for model, values in (("BeatCal-CVAE", full), ("No dynamic loss", ablated)):
            summaries.append(dict(model=model, metric=key, label=label, **describe(values)))
        delta = [f-a for f, a in zip(full, ablated)]
        for seed, f, a, d in zip(seeds, full, ablated, delta):
            differences.append(dict(seed=seed, metric=key, full=f, no_dynamic=a, delta_full_minus_no_dynamic=d))
        improved = sum(d < 0 if direction == "lower" else d > 0 for d in delta)
        paired.append(dict(metric=key, label=label, better=direction, full_mean=statistics.mean(full),
                           no_dynamic_mean=statistics.mean(ablated), improved_seeds=improved,
                           **describe(delta)))
    return summaries, differences, paired


def write_csv(path, records):
    fields = list(records[0])
    for record in records:
        fields.extend(key for key in record if key not in fields)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--full-root", type=Path, default=Path("runs/paper_v5_3_curriculum_rrfixed"))
    parser.add_argument("--ablated-root", type=Path, default=Path("runs/paper_v5_3_curriculum"))
    parser.add_argument("--afdb-root", type=Path, default=Path("data/processed/afdb"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/beatcal_dynamic_comparison_rrfixed"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    resolve = lambda p: (project / p).resolve() if not p.is_absolute() else p.resolve()
    full_root, ablated_root = resolve(args.full_root), resolve(args.ablated_root)
    afdb, output = resolve(args.afdb_root), resolve(args.output_root)
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError("Provide at least two unique paired seeds")
    for source in (full_root, ablated_root, afdb):
        if output == project or output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Comparison output must be separate from source directories")
    sys.path.insert(0, str(project / "src"))
    from af_pinn_gen.data.signal_features import RHYTHM_TARGET_VERSION
    if RHYTHM_TARGET_VERSION != 2:
        raise ValueError("Apply the RR adjacency fix before evaluation")
    real_path = afdb / "external/signals.npy"
    real = np.load(real_path, mmap_mode="r")
    if len(real) < args.num_samples:
        raise ValueError("Not enough real reference windows")
    code_paths = [project / "src/af_pinn_gen/data/signal_features.py",
                  project / "src/af_pinn_gen/evaluate.py", project / "scripts/analyze_rhythm_coverage.py",
                  Path(__file__).resolve()]
    manifest = dict(protocol_version=2, seeds=args.seeds, samples_per_seed=args.num_samples,
                    python=sys.version, numpy=np.__version__, real_signals=str(real_path),
                    real_sha256=sha256(real_path), code_sha256={str(p): sha256(p) for p in code_paths}, inputs=[])
    tasks = []
    for seed in args.seeds:
        full_dir = full_root / "rpeak_offset_full" / f"seed_{seed}"
        ablated_dir = ablated_root / "rpeak_offset_no_dynamic_loss" / f"seed_{seed}"
        config = validate_config_pair(full_dir, ablated_dir, seed)
        paths = [p / "generated_afdb_matched.npz" for p in (full_dir, ablated_dir)]
        latent_match = validate_archive_pair(*paths, args.num_samples, config)
        if real.shape[1:] != (round(config["data"]["target_fs"] * config["data"]["duration_seconds"]),):
            raise ValueError("Real/generated window length mismatch")
        for model, source, directory in zip(("BeatCal-CVAE", "No dynamic loss"), paths, (full_dir, ablated_dir)):
            manifest["inputs"].append(dict(model=model, seed=seed, archive=str(source), sha256=sha256(source),
                                           config_sha256=sha256(directory / "effective_config.yaml"),
                                           latent_inputs_identical=latent_match))
            tasks.append((model, seed, source))
        print(f"PASS seed={seed}: configs, conditions, sample counts; same latents={latent_match}", flush=True)
    if args.check_only:
        print("CHECK PASSED. No reports or source files were changed.", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison_complete.json").unlink(missing_ok=True)
    (output / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg")
    env["PYTHONPATH"] = str(project / "src") + os.pathsep + env.get("PYTHONPATH", "")
    records, rhythms = [], {}
    for model, seed, source in tasks:
        tag = "full" if model == "BeatCal-CVAE" else "no_dynamic"
        destination = output / tag / f"seed_{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        quality_path = destination / "quality.json"
        common = ["--generated", str(source), "--real-root", str(afdb), "--maximum", str(args.num_samples), "--seed", str(seed)]
        commands = [
            [sys.executable, "-u", "-m", "af_pinn_gen.evaluate", *common, "--split", "external", "--output", str(quality_path)],
            [sys.executable, "-u", str(project / "scripts/analyze_rhythm_coverage.py"), *common,
             "--real-split", "external", "--output-dir", str(destination / "rhythm")],
        ]
        for command in commands:
            print("RUN " + " ".join(command), flush=True)
            subprocess.run(command, cwd=project, env=env, check=True)
        quality = load_json(quality_path)
        rhythm = load_json(destination / "rhythm/rhythm_coverage.json")
        if quality["num_generated"] != args.num_samples or quality["num_real"] != args.num_samples:
            raise ValueError("Quality evaluation sample count mismatch")
        record = dict(model=model, seed=seed, **flatten(quality, "quality"), **flatten(rhythm, "rhythm"))
        records.append(record)
        rhythms[(model, seed)] = rhythm
    for seed in args.seeds:
        check_real_reference(rhythms[("BeatCal-CVAE", seed)], rhythms[("No dynamic loss", seed)])
    summary, differences, paired = summarize(records, args.seeds)
    for name, data in (("comparison_per_seed.csv", records), ("comparison_summary.csv", summary),
                       ("paired_differences_per_seed.csv", differences), ("paired_summary.csv", paired)):
        write_csv(output / name, data)
    report = ["# BeatCal-CVAE dynamic-loss ablation", "",
              "Saved generated signals were re-evaluated with the same corrected metric code. "
              "No model training or sample generation was performed. Original files were preserved.", "",
              "Pairing unit: generator seed. Difference = full minus no-dynamic-loss. "
              "Negative differences favor full for errors/distances; positive differences favor full for density/coverage. "
              "Intervals are t intervals across paired seeds, not across individual ECG windows.", "",
              "| Metric | Full mean | No-dynamic mean | Paired delta mean [95% CI] | Seeds favoring full |",
              "|---|---:|---:|---:|---:|"]
    for row in paired:
        report.append(f"| {row['label']} | {row['full_mean']:.6f} | {row['no_dynamic_mean']:.6f} | "
                      f"{row['mean']:+.6f} [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] | "
                      f"{row['improved_seeds']}/{row['n']} |")
    report += ["", "The condition arrays and real reference moments were checked within each seed. "
               "Latent-array equality is recorded in comparison_manifest.json. "
               "The quality and rhythm coverage metrics use different feature spaces. "
               "No downstream classification conclusions follow from this comparison alone."]
    (output / "comparison_report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    (output / "comparison_complete.json").write_text(json.dumps(dict(completed=True, seeds=args.seeds,
        rows=len(records), metrics=len(METRICS), output=str(output)), indent=2), encoding="utf-8")
    print(f"COMPARISON COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    main()
