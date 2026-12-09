"""Reproducible chapter-five figures from final ECGs, never latent beat schedules.

All distribution panels use one generator seed and the same real AFDB reference.
No generated sample is selected for visual similarity, and invalid RR windows are
counted explicitly. Published three-seed tables are not overwritten by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from af_pinn_gen.data.signal_features import detect_r_peaks, extract_window_features, rr_statistics

ORDER = ("ecgsyn", "plain_cvae", "wgan_gp", "pulse2pulse", "sssd_ecg", "ours")
LABELS = {
    "real": "Real AFDB", "ecgsyn": "Modified AF-ECGSYN",
    "plain_cvae": "Plain conditional CVAE", "wgan_gp": "Conditional WGAN-GP",
    "pulse2pulse": "Pulse2Pulse", "sssd_ecg": "SSSD-ECG", "ours": "Ours (V5.3)",
}
SHORT = {**LABELS, "ecgsyn": "AF-ECGSYN", "plain_cvae": "CVAE", "wgan_gp": "WGAN-GP", "ours": "Ours"}
COLORS = {"real": "#7d8792", "ecgsyn": "#a48654", "plain_cvae": "#9b79ab",
          "wgan_gp": "#d08b62", "pulse2pulse": "#6384ad", "sssd_ecg": "#82749c", "ours": "#007f73"}
VERSION = 2  # RR statistics retain original adjacency, including entropy templates.


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def rr_window(peaks: np.ndarray, fs: float) -> dict[str, object]:
    rhythm = rr_statistics(np.diff(peaks) / fs)
    return {"valid": bool(rhythm.left.size), "rr": rhythm.valid_rr,
            "delta": rhythm.delta, "lag": rhythm.lag1}


def features(signals: np.ndarray, fs: float, scale: float) -> dict[str, np.ndarray]:
    rows = {name: [] for name in ("hr", "cv", "fwave", "valid", "lag", "rmssd")}
    pooled_rr, pooled_delta = [], []
    for index, signal in enumerate(signals):
        ecg = np.asarray(signal, dtype=np.float32) * scale
        peaks = detect_r_peaks(ecg, fs)
        measured, _ = extract_window_features(ecg, fs, peaks)
        beat = rr_window(peaks, fs)
        rows["hr"].append(measured.mean_hr)
        rows["cv"].append(measured.rr_cv)
        rows["fwave"].append(measured.fwave_hz)
        rows["rmssd"].append(measured.rmssd_ms)
        rows["valid"].append(beat["valid"])
        rows["lag"].append(beat["lag"])
        if beat["valid"]:
            pooled_rr.append(beat["rr"])
            pooled_delta.append(beat["delta"])
        if (index + 1) % 500 == 0:
            print(f"  extracted {index + 1}/{len(signals)}", flush=True)
    result = {name: np.asarray(values) for name, values in rows.items()}
    result["pooled_rr"] = np.concatenate(pooled_rr) if pooled_rr else np.empty(0)
    result["pooled_delta"] = np.concatenate(pooled_delta) if pooled_delta else np.empty(0)
    return result


def load_features(path: Path, cache: Path, *, indices=None, maximum=2000, fs=250., scale=5.):
    fingerprint = {"sha256": sha256(path), "version": VERSION, "maximum": maximum,
                   "indices": None if indices is None else hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest(),
                   "fs": fs, "scale": scale}
    cached = cache.with_suffix(".npz")
    metadata = cache.with_suffix(".json")
    if cached.exists() and metadata.exists() and json.loads(metadata.read_text()) == fingerprint:
        with np.load(cached, allow_pickle=False) as stored:
            result = {name: stored[name] for name in stored.files}
        print(f"Cache: {cache.name}", flush=True)
        return result, fingerprint
    if path.suffix == ".npy":
        signals = np.load(path, mmap_mode="r")
        signals = np.asarray(signals[indices] if indices is not None else signals[:maximum])
        conditions = None
    else:
        with np.load(path, allow_pickle=False) as archive:
            signals = np.asarray(archive["signals"][:maximum])
            fs = float(archive["fs"].item())
            scale = float(archive["amplitude_scale_mv"].item())
            conditions = archive["conditions_physical"][:maximum] if "conditions_physical" in archive.files else None
        if fs != fingerprint["fs"] or scale != fingerprint["scale"]:
            raise ValueError(f"Sampling rate or amplitude scale mismatch in {path}")
    if signals.ndim == 3 and signals.shape[1] == 1:
        signals = signals[:, 0]
    if signals.ndim != 2 or signals.shape[1] != 2500 or not np.all(np.isfinite(signals)):
        raise ValueError(f"Expected finite [N,2500] signals in {path}, got {signals.shape}")
    result = features(signals, fs, scale)
    if conditions is not None:
        result["targets"] = np.asarray(conditions, dtype=float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cached, **result)
    metadata.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return result, fingerprint


def inside(f, extent):
    return (f["valid"].astype(bool) & (f["hr"] >= extent[0]) & (f["hr"] <= extent[1])
            & (f["cv"] >= extent[2]) & (f["cv"] <= extent[3]))


def reference_contour(real, extent):
    mask = real["valid"].astype(bool)
    hist, xe, ye = np.histogram2d(real["hr"][mask], real["cv"][mask], bins=(50, 40),
                                 range=(extent[:2], extent[2:]))
    smooth = gaussian_filter(hist.T, sigma=1.0)
    ordered = np.sort(smooth.ravel())[::-1]
    if not ordered.sum():
        raise ValueError("No valid real reference windows inside the plotting domain")
    threshold = ordered[np.searchsorted(np.cumsum(ordered), .90 * ordered.sum())]
    return (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, smooth, threshold


def save(fig, output, stem):
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13,
                         "axes.labelsize": 12, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .8, "savefig.pad_inches": .08})


def marginal_distance(real, generated, key):
    return float(wasserstein_distance(real[key][real["valid"].astype(bool)],
                                     generated[key][generated["valid"].astype(bool)]))


def joint_figure(data, output, seed, extent):
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 9.0), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.05, h_pad=.04, wspace=.04, hspace=.08)
    artists = []
    reference = reference_contour(data["real"], extent)
    for index, name in enumerate(("real", *ORDER)):
        ax = axes.flat[index]
        f = data[name]
        valid = f["valid"].astype(bool)
        artist = ax.hexbin(f["hr"][valid], f["cv"][valid], C=np.ones(valid.sum()) / len(valid),
                           reduce_C_function=np.sum, gridsize=(25, 16), extent=extent,
                           mincnt=1, cmap="viridis")
        artists.append(artist)
        x, y, z, level = reference
        ax.contour(x, y, z, levels=[level], colors=["#cf4d3f"], linewidths=1.15, linestyles="--")
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ax.set_title(f"({chr(97 + index)}) {LABELS[name]}", loc="left", pad=7,
                     color=COLORS["ours"] if name == "ours" else "#202a34",
                     fontweight="bold" if name == "ours" else "normal")
        ax.set_xticks([40, 100, 160, 220])
        ax.set_yticks([0, .2, .4, .6])
        if index % 3 == 0:
            ax.set_ylabel("RR coefficient of variation")
        if index >= 4:
            ax.set_xlabel("Mean heart rate (bpm)")
        else:
            ax.tick_params(labelbottom=False)
        if index % 3:
            ax.tick_params(labelleft=False)
        valid_fraction = valid.mean()
        out_fraction = (valid & ~inside(f, extent)).sum() / max(valid.sum(), 1)
        ax.text(.03, .97, f"RR-valid {valid_fraction:.1%}\nOutside view {out_fraction:.2%}",
                transform=ax.transAxes, va="top", fontsize=11.5,
                bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none", "pad": 2.3})
        ax.grid(alpha=.12, linewidth=.5)
        if name == "ours":
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(COLORS["ours"])
                spine.set_linewidth(1.8)
    vmax = max(float(artist.get_array().max()) for artist in artists if artist.get_array().size)
    vmin = 1. / max(len(f["valid"]) for f in data.values())
    norm = LogNorm(vmin=vmin, vmax=vmax)
    for artist in artists:
        artist.set_norm(norm)
    colorbar = fig.colorbar(artists[0], ax=list(axes.flat[:6]), location="right", fraction=.025, pad=.018)
    colorbar.set_label("Fraction of windows per hexagon (log scale)", fontsize=12)
    colorbar.ax.tick_params(labelsize=11)
    for index, (key, title) in enumerate((("hr", "(h) HR marginal distance"), ("cv", "(i) RR-CV marginal distance")), start=7):
        ax = axes.flat[index]
        distances = [marginal_distance(data["real"], data[name], key) for name in ORDER]
        ys = np.arange(len(ORDER))
        ax.barh(ys, distances, height=.60, color=[COLORS["ours"] if n == "ours" else "#c5cbd0" for n in ORDER])
        ax.set_yticks(ys, [SHORT[n] for n in ORDER], fontsize=11.5)
        ax.invert_yaxis()
        for row, value in zip(ys, distances):
            ax.text(value + .025 * max(distances), row, f"{value:.3f}", va="center", fontsize=11)
        ax.set_xlim(0, max(distances) * 1.45)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Wasserstein distance" + (" (bpm)" if key == "hr" else ""), fontsize=11)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle(f"Joint rhythm distributions | seed {seed} | 2,000 ECGs per model", fontsize=14, fontweight="bold")
    fig.supxlabel("Dashed red contour: central 90% of smoothed real density in the displayed condition domain", fontsize=11)
    save(fig, output, "figure_hr_rrcv_all_models")


def normalized_hist(values, bins):
    values = finite(values)
    counts, _ = np.histogram(values, bins=bins)
    return counts / max(len(values), 1) / np.diff(bins)


def dynamics_figure(data, output, seed):
    spec = (("pooled_rr", "RR interval", "RR (s)", np.linspace(.25, 2.5, 51)),
            ("pooled_delta", "Successive RR difference", r"$\Delta$RR (s)", np.linspace(-2.25, 2.25, 61)),
            ("lag", "Window-level lag-1", "Lag-1 correlation", np.linspace(-1, 1, 42)))
    fig, axes = plt.subplots(len(ORDER), 3, figsize=(9.1, 10.5), sharex="col", sharey="col", layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.04, h_pad=.03, wspace=.02, hspace=.05)
    for column, (key, title, xlabel, bins) in enumerate(spec):
        real_values = finite(data["real"][key])
        real_y = normalized_hist(real_values, bins)
        gen_y = {name: normalized_hist(data[name][key], bins) for name in ORDER}
        ymax = max([float(real_y.max()), *[float(y.max()) for y in gen_y.values()]]) * 1.38
        for row, name in enumerate(ORDER):
            ax = axes[row, column]
            values = finite(data[name][key])
            ax.stairs(real_y, bins, fill=True, color="#cdd2d6", alpha=.80, linewidth=.5)
            ax.stairs(gen_y[name], bins, color=COLORS[name], linewidth=2.0 if name == "ours" else 1.45)
            ax.set(xlim=(bins[0], bins[-1]), ylim=(0, ymax))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            w = float(wasserstein_distance(real_values, values)) if len(values) else float("nan")
            label = f"W = {w:.3f}" if np.isfinite(w) else "No valid values"
            ax.text(.97, .94, label, ha="right", va="top", transform=ax.transAxes, fontsize=11.5,
                    color=COLORS["ours"] if name == "ours" else "#293440")
            if column == 0:
                ax.set_ylabel(SHORT[name] + "\nDensity", fontsize=11,
                              color=COLORS["ours"] if name == "ours" else "#202a34")
            if row == 0:
                ax.set_title(title, fontsize=13, fontweight="bold")
            if row == len(ORDER) - 1:
                ax.set_xlabel(xlabel)
            if name == "ours":
                ax.set_facecolor("#f0f8f6")
            ax.grid(alpha=.12, linewidth=.5)
    handles = [Line2D([0], [0], color="#a5adb4", lw=5, label="Real AFDB"),
               Line2D([0], [0], color="#405569", lw=1.8, label="Generated model in each row")]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=11)
    fig.supxlabel(f"All panels: same bins and column-wise y limits; seed {seed}; W uses the full finite distribution", fontsize=10)
    save(fig, output, "figure_rr_dynamics_all_models")


def condition_figure(data, output, seed):
    models = ("ecgsyn", "plain_cvae", "wgan_gp", "ours")
    spec = (("hr", 0, "Heart rate", "bpm", (35, 220)),
            ("cv", 1, "RR variability (RR-CV)", "", (0, .6)),
            ("fwave", 2, "f-wave frequency", "Hz", (3, 12)))
    fig, axes = plt.subplots(4, 3, figsize=(8.8, 9.4), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.04, h_pad=.02, wspace=.03, hspace=.05)
    for column, (key, target_column, title, unit, target_range) in enumerate(spec):
        values = np.concatenate([data[n][key] for n in models] + [data[n]["targets"][:, target_column] for n in models])
        low, high = min(target_range[0], float(values.min())), max(target_range[1], float(values.max()))
        span = high - low
        limits = (low - .025 * span, high + .025 * span)
        for row, name in enumerate(models):
            ax = axes[row, column]
            target = data[name]["targets"][:, target_column]
            measured = data[name][key]
            valid = data[name]["valid"].astype(bool) if key != "fwave" else np.ones(len(target), dtype=bool)
            ax.scatter(target[valid], measured[valid], s=4.8, alpha=.27, c=COLORS[name], edgecolors="none", rasterized=True)
            if np.any(~valid):
                ax.scatter(target[~valid], measured[~valid], s=8, alpha=.28, c="#666666", marker="x", linewidths=.4)
            ax.plot(limits, limits, ls="--", color="#353c42", lw=1)
            mae = float(np.mean(np.abs(measured - target)))
            ax.text(.04, .95, f"MAE {mae:.3f}" + (f" {unit}" if unit else ""), transform=ax.transAxes,
                    va="top", fontsize=10.5, bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 1.2})
            ax.set(xlim=limits, ylim=limits)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(alpha=.15, linewidth=.5)
            if column == 0:
                ax.set_ylabel(SHORT[name] + "\nMeasured", fontsize=11.5,
                              color=COLORS["ours"] if name == "ours" else "#202a34")
            if row == 0:
                ax.set_title(title, fontsize=12.5, fontweight="bold")
            if row == 3:
                ax.set_xlabel("Target" + (f" ({unit})" if unit else ""))
                ax.set_facecolor("#f0f8f6")
    fig.suptitle(f"Target-to-output control | seed {seed} | 2,000 ECGs per conditional model", fontsize=13.5, fontweight="bold")
    fig.supxlabel("Dashed line: exact target agreement. Gray crosses, when present: insufficient valid RR intervals.", fontsize=9.5)
    save(fig, output, "figure_condition_response_seed42")


def model_paths(root, imported, seed):
    return {
        "ours": root / f"runs/paper_v5_3_curriculum/rpeak_offset_full/seed_{seed}/generated_afdb_matched.npz",
        "ecgsyn": root / f"runs/comparison_baselines/ecgsyn/seed_{seed}/generated_afdb_matched.npz",
        "plain_cvae": root / f"runs/paper_ablations/plain_cvae/seed_{seed}/generated_afdb_matched.npz",
        "wgan_gp": root / f"runs/comparison_baselines/wgan_gp/seed_{seed}/generated_afdb_matched.npz",
        "pulse2pulse": imported / f"pulse2pulse_es200/seed_{seed}/generated_afdb_matched.npz",
        "sssd_ecg": imported / f"sssd_ecg/seed_{seed}/generated_afdb_matched.npz",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--import-root", type=Path, default=ROOT / "paper_material_import/chapter5_external_seed42")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "manuscript/latex_chapters_1_5_multimodel_cn/figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maximum", type=int, default=2000)
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    paths = model_paths(args.project_root, args.import_root, args.seed)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required raw waveforms missing:\n" + "\n".join(missing))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output.parent / "feature_cache"
    data, sources = {}, {}
    for name in ORDER:
        print(f"Extracting {name}", flush=True)
        data[name], fingerprint = load_features(paths[name], cache / name, maximum=args.maximum)
        sources[name] = {"path": str(paths[name].resolve()), **fingerprint}
        if len(data[name]["hr"]) != args.maximum:
            raise ValueError(f"{name} does not contain the expected {args.maximum} windows")
    # Use the exact AFDB windows that supplied the seed-42 target conditions.
    indices_file = paths["ours"].with_name("afdb_matched_conditions.indices.npy")
    indices = np.load(indices_file, allow_pickle=False)[:args.maximum]
    if indices.dtype.kind not in "iu" or len(np.unique(indices)) != args.maximum:
        raise ValueError("Expected unique integer AFDB reference indices")
    reference = args.project_root / "data/processed/afdb/external/signals.npy"
    data["real"], fingerprint = load_features(reference, cache / "real", maximum=args.maximum, indices=indices)
    sources["real"] = {"path": str(reference.resolve()), "indices_path": str(indices_file.resolve()), **fingerprint}
    matched_targets = all(np.array_equal(data[name]["targets"], data["ours"]["targets"])
                          for name in ("ecgsyn", "plain_cvae", "wgan_gp"))
    if not matched_targets:
        raise ValueError("Conditional models do not share the same target condition list")
    extent = (35., 220., 0., .6)
    report = {"generator_seed": args.seed, "display_domain": list(extent), "sources": sources,
              "conditional_target_lists_identical": matched_targets,
              "feature_extractor_sha256": sha256(ROOT / "src/af_pinn_gen/data/signal_features.py"),
              "rr_valid_definition": "At least two detected RR intervals in [0.25,2.5] s",
              "joint_density_denominator": "All 2000 windows, including invalid windows in the denominator",
              "marginal_W1": "Computed over valid-RR windows, without display-domain truncation", "models": {}}
    for name, f in data.items():
        valid = f["valid"].astype(bool)
        entry = {"n": len(valid), "valid_rr_fraction": float(valid.mean()),
                 "outside_display_fraction_of_valid": float((valid & ~inside(f, extent)).sum() / max(valid.sum(), 1)),
                 "hr_wasserstein_valid": marginal_distance(data["real"], f, "hr"),
                 "rr_cv_wasserstein_valid": marginal_distance(data["real"], f, "cv")}
        for key in ("pooled_rr", "pooled_delta", "lag"):
            entry[key + "_wasserstein"] = float(wasserstein_distance(finite(data["real"][key]), finite(f[key])))
        if "targets" in f:
            entry["condition_mae_all_windows"] = {key: float(np.mean(np.abs(f[key] - f["targets"][:, column])))
                                                  for key, column in (("hr", 0), ("cv", 1), ("fwave", 2))}
        report["models"][name] = entry
    (output.parent / "figure_data_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if not args.features_only:
        style()
        joint_figure(data, output, args.seed, extent)
        dynamics_figure(data, output, args.seed)
        condition_figure(data, output, args.seed)
    print(json.dumps(report["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
