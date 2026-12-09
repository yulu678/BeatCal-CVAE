from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .data.signal_features import RHYTHM_TARGET_NAMES

class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes: list[int] | tuple[int, ...]):
        super().__init__()
        self.fft_sizes = [int(size) for size in fft_sizes]

    @staticmethod
    def _magnitude(x: torch.Tensor, n_fft: int) -> torch.Tensor:
        x = x.squeeze(1)
        hop = max(1, n_fft // 4)
        window = torch.hann_window(n_fft, dtype=x.dtype, device=x.device)
        spectrum = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=window,
            center=True,
            return_complex=True,
        )
        return spectrum.abs().clamp_min(1e-7)

    def forward(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        for n_fft in self.fft_sizes:
            estimate_magnitude = self._magnitude(estimate, n_fft)
            target_magnitude = self._magnitude(target, n_fft)
            spectral_convergence = torch.linalg.vector_norm(
                target_magnitude - estimate_magnitude
            ) / torch.linalg.vector_norm(target_magnitude).clamp_min(1e-7)
            log_magnitude = F.l1_loss(
                torch.log(estimate_magnitude), torch.log(target_magnitude)
            )
            losses.append(spectral_convergence + log_magnitude)
        return torch.stack(losses).mean()


def batch_spectral_moment_loss(
    estimate: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Match the batch-average log spectrum and first two signal moments.

    This is the differentiable counterpart of the validation criterion used by
    the Pulse2Pulse baseline.  Unlike paired reconstruction terms, it can also
    supervise samples drawn directly from the CVAE prior.
    """
    # CUDA half-precision FFT only supports power-of-two signal lengths.  The
    # paper segments contain 2500 samples, so keep this loss in float32 even
    # when the surrounding training step uses automatic mixed precision.
    estimate = estimate.float()
    target = target.float()
    estimate_spectrum = torch.log1p(torch.abs(torch.fft.rfft(estimate, dim=-1)))
    target_spectrum = torch.log1p(torch.abs(torch.fft.rfft(target, dim=-1)))
    spectral = F.l1_loss(
        estimate_spectrum.mean(dim=0), target_spectrum.mean(dim=0)
    )
    moments = torch.abs(estimate.mean() - target.mean()) + torch.abs(
        estimate.std() - target.std()
    )
    return spectral + moments


def conditioned_spectral_moment_loss(
    estimate: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Match spectra and moments for condition-aligned sample pairs.

    Each real validation/training window supplies the condition used for the
    corresponding prior sample.  Keeping the comparison per sample prevents a
    generator from improving only the batch marginal while ignoring target HR,
    RR-CV, or f-wave frequency.  As with the batch variant, float32 avoids the
    non-power-of-two CUDA half-FFT restriction for 2500-sample windows.
    """
    estimate = estimate.float()
    target = target.float()
    estimate_spectrum = torch.log1p(torch.abs(torch.fft.rfft(estimate, dim=-1)))
    target_spectrum = torch.log1p(torch.abs(torch.fft.rfft(target, dim=-1)))
    spectral = torch.mean(torch.abs(estimate_spectrum - target_spectrum))
    estimate_mean = estimate.mean(dim=-1)
    target_mean = target.mean(dim=-1)
    estimate_std = estimate.std(dim=-1, unbiased=False)
    target_std = target.std(dim=-1, unbiased=False)
    moments = torch.mean(torch.abs(estimate_mean - target_mean)) + torch.mean(
        torch.abs(estimate_std - target_std)
    )
    return spectral + moments


def frequency_band_rms(
    signal: torch.Tensor,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
) -> torch.Tensor:
    """Return differentiable RMS energy restricted to one frequency band."""
    values = signal.float()
    length = int(values.shape[-1])
    spectrum = torch.fft.rfft(values, dim=-1, norm="ortho")
    frequencies = torch.fft.rfftfreq(
        length,
        d=1.0 / max(float(sample_rate_hz), 1e-6),
        device=values.device,
    )
    mask = (frequencies >= float(low_hz)) & (frequencies <= float(high_hz))
    if not bool(mask.any()):
        return values.new_zeros(())
    filtered = torch.fft.irfft(
        spectrum * mask.view(1, 1, -1),
        n=length,
        dim=-1,
        norm="ortho",
    )
    return torch.sqrt(torch.mean(filtered.square()) + 1e-8)


def qrs_anchor_consistency_loss(
    refined: torch.Tensor,
    structured: torch.Tensor,
    refiner_gate: torch.Tensor,
    baseline_window_samples: int,
) -> torch.Tensor:
    """Preserve the pre-refiner waveform and slopes around anchored R peaks."""
    protection = (1.0 - refiner_gate.float()).clamp(0.0, 1.0)
    denominator = protection.sum().clamp_min(1.0)
    waveform = (
        torch.abs(refined.float() - structured.float()) * protection
    ).sum() / denominator
    refined_slope = refined.float()[:, :, 1:] - refined.float()[:, :, :-1]
    structured_slope = (
        structured.float()[:, :, 1:] - structured.float()[:, :, :-1]
    )
    slope_protection = torch.maximum(
        protection[:, :, 1:], protection[:, :, :-1]
    )
    slope = (
        torch.abs(refined_slope - structured_slope) * slope_protection
    ).sum() / slope_protection.sum().clamp_min(1.0)
    refined_prominence = qrs_prominence_proxy(
        refined, baseline_window_samples
    )
    structured_prominence = qrs_prominence_proxy(
        structured, baseline_window_samples
    )
    prominence = F.smooth_l1_loss(
        refined_prominence, structured_prominence
    )
    return waveform + slope + prominence


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())


def time_derivative(field: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    if not time.requires_grad:
        raise RuntimeError("time.requires_grad must be True for PINN residuals")
    return torch.autograd.grad(
        outputs=field,
        inputs=time,
        grad_outputs=torch.ones_like(field),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def beat_dynamic_features(
    beat_rr: torch.Tensor,
    beat_mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Differentiable short-window features of generated beat intervals."""
    pair_mask = beat_mask[:, :-1] & beat_mask[:, 1:]
    pair_weight = pair_mask.to(beat_rr.dtype)
    pair_count = pair_weight.sum(dim=1).clamp_min(1.0)
    left, right = beat_rr[:, :-1], beat_rr[:, 1:]
    delta = right - left
    rmssd_ms = torch.sqrt(
        (delta.square() * pair_weight).sum(dim=1) / pair_count + 1e-8
    ) * 1000.0
    pnn50 = (
        torch.sigmoid((delta.abs() - 0.05) / 0.01) * pair_weight
    ).sum(dim=1) / pair_count
    delta_mean = (delta * pair_weight).sum(dim=1) / pair_count
    delta_std_ms = torch.sqrt(
        ((delta - delta_mean.unsqueeze(1)).square() * pair_weight).sum(dim=1)
        / pair_count
        + 1e-8
    ) * 1000.0

    left_mean = (left * pair_weight).sum(dim=1) / pair_count
    right_mean = (right * pair_weight).sum(dim=1) / pair_count
    left_centered = left - left_mean.unsqueeze(1)
    right_centered = right - right_mean.unsqueeze(1)
    covariance = (left_centered * right_centered * pair_weight).sum(dim=1) / pair_count
    left_variance = (left_centered.square() * pair_weight).sum(dim=1) / pair_count
    right_variance = (right_centered.square() * pair_weight).sum(dim=1) / pair_count
    lag1 = covariance / torch.sqrt(left_variance * right_variance + 1e-8)
    return {
        "rmssd_ms": rmssd_ms,
        "pnn50": pnn50,
        "rr_lag1": lag1,
        "delta_rr_std_ms": delta_std_ms,
    }, pair_weight.sum(dim=1)


def _masked_smooth_l1(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if not bool(mask.any()):
        return predicted.new_zeros(())
    return F.smooth_l1_loss(predicted[mask] / scale, target[mask] / scale)


def extreme_amplitude_span(
    signal: torch.Tensor,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
) -> torch.Tensor:
    """Differentiable robust extreme range for each ECG window.

    The computation is forced to float32 because CUDA quantiles are not
    available for half precision under automatic mixed precision.
    """
    values = signal.float()
    low = torch.quantile(values, lower_quantile, dim=-1)
    high = torch.quantile(values, upper_quantile, dim=-1)
    return (high - low).squeeze(1)


def qrs_prominence_proxy(
    signal: torch.Tensor,
    baseline_window_samples: int = 101,
    prominence_quantile: float = 0.995,
) -> torch.Tensor:
    """Estimate QRS prominence relative to a differentiable local baseline.

    Absolute residuals support both upright and inverted QRS complexes.  The
    upper quantile captures recurrent R-like deflections without allowing one
    isolated artifact to determine the complete training signal.
    """
    values = signal.float()
    length = values.shape[-1]
    kernel = min(max(3, int(baseline_window_samples)), length)
    if kernel % 2 == 0:
        kernel = max(1, kernel - 1)
    if kernel <= 1:
        baseline = values.mean(dim=-1, keepdim=True)
    else:
        padded = F.pad(values, (kernel // 2, kernel // 2), mode="reflect")
        baseline = F.avg_pool1d(padded, kernel_size=kernel, stride=1)
    residual = torch.abs(values - baseline)
    peak = torch.quantile(residual, prominence_quantile, dim=-1)
    background = torch.quantile(residual, 0.50, dim=-1)
    return (peak - background).clamp_min(0.0).squeeze(1)


def qrs_quantile_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    quantiles: list[float] | tuple[float, ...] = (0.10, 0.50, 0.90),
    scale: float = 0.2,
) -> torch.Tensor:
    """Match batch-level QRS prominence quantiles differentiably."""
    if predicted.numel() == 0:
        return predicted.new_zeros(())
    q = predicted.new_tensor([float(value) for value in quantiles]).clamp(
        0.0, 1.0
    )
    predicted_quantiles = torch.quantile(predicted.float(), q, dim=0)
    target_quantiles = torch.quantile(target.float(), q, dim=0)
    return F.smooth_l1_loss(
        predicted_quantiles / max(float(scale), 1e-6),
        target_quantiles / max(float(scale), 1e-6),
    )


class LossComputer(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.stft = MultiResolutionSTFTLoss(self.config.get("stft_fft_sizes", [64, 128, 256]))

    def weights(self, epoch: int) -> dict[str, float]:
        kl_warmup = max(1, int(self.config.get("kl_warmup_epochs", 1)))
        kl_factor = min(1.0, max(0.0, (epoch + 1) / kl_warmup))
        start = int(self.config.get("physics_start_epoch", 0))
        warmup = max(1, int(self.config.get("physics_warmup_epochs", 1)))
        physics_factor = min(1.0, max(0.0, (epoch - start + 1) / warmup))
        return {
            "waveform_l1": float(self.config.get("waveform_l1", 1.0)),
            "mrstft": float(self.config.get("mrstft", 0.0)),
            "kl": float(self.config.get("kl", 0.0)) * kl_factor,
            "phase_ode": float(self.config.get("phase_ode", 0.0)) * physics_factor,
            "fwave_ode": float(self.config.get("fwave_ode", 0.0)) * physics_factor,
            "rhythm_condition": float(self.config.get("rhythm_condition", 0.0)) * physics_factor,
            "fwave_condition": float(self.config.get("fwave_condition", 0.0)) * physics_factor,
            "fwave_supervision": float(self.config.get("fwave_supervision", 0.0)),
            "baseline_smooth": float(self.config.get("baseline_smooth", 0.0)),
            "rhythm_rmssd": float(self.config.get("rhythm_rmssd", 0.0)) * physics_factor,
            "rhythm_pnn50": float(self.config.get("rhythm_pnn50", 0.0)) * physics_factor,
            "rhythm_lag1": float(self.config.get("rhythm_lag1", 0.0)) * physics_factor,
            "rhythm_delta_std": float(self.config.get("rhythm_delta_std", 0.0))
            * physics_factor,
            "qrs_prominence": float(self.config.get("qrs_prominence", 0.0)),
            "qrs_prominence_quantiles": float(
                self.config.get("qrs_prominence_quantiles", 0.0)
            ),
            "qrs_polarity": float(self.config.get("qrs_polarity", 0.0)),
            "extreme_amplitude": float(self.config.get("extreme_amplitude", 0.0)),
            "ventricular_fwave_ratio": float(
                self.config.get("ventricular_fwave_ratio", 0.0)
            ),
            "residual_rms": float(self.config.get("residual_rms", 0.0)),
            "residual_total_variation": float(
                self.config.get("residual_total_variation", 0.0)
            ),
            "qrs_anchor_consistency": float(
                self.config.get("qrs_anchor_consistency", 0.0)
            ),
            "residual_fwave_band_rms": float(
                self.config.get("residual_fwave_band_rms", 0.0)
            ),
        }

    def forward(
        self,
        output: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
        generator: nn.Module,
        epoch: int,
        compute_physics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        weights = self.weights(epoch)
        zero = output["ecg"].new_zeros(())
        amplitude_scale = float(self.config.get("morphology_loss_scale", 0.2))
        amplitude_scale = max(amplitude_scale, 1e-6)
        qrs_window = int(self.config.get("qrs_baseline_window_samples", 101))
        ratio_floor = float(
            self.config.get("ventricular_fwave_ratio_floor", 2.0)
        )
        ratio_floor = max(ratio_floor, 1e-6)
        generated_prominence = zero
        real_prominence = zero
        generated_extreme = zero
        real_extreme = zero
        ventricular_fwave_ratio = zero
        qrs_prominence_loss = zero
        qrs_quantiles_loss = zero
        qrs_polarity_loss = zero
        extreme_amplitude_loss = zero
        ratio_loss = zero
        neural_residual = output.get(
            "neural_residual", torch.zeros_like(output["ecg"])
        )
        residual_rms_loss = torch.sqrt(
            torch.mean(neural_residual.square()) + 1e-8
        )
        residual_tv_loss = torch.mean(
            torch.abs(
                neural_residual[:, :, 1:] - neural_residual[:, :, :-1]
            )
        )
        qrs_anchor_loss = zero
        if weights["qrs_anchor_consistency"] > 0.0:
            qrs_anchor_loss = qrs_anchor_consistency_loss(
                output["ecg"],
                output.get("structured_ecg", output["ecg"]),
                output.get("refiner_gate", torch.ones_like(output["ecg"])),
                qrs_window,
            )
        residual_fwave_band_loss = zero
        if weights["residual_fwave_band_rms"] > 0.0:
            residual_fwave_band_loss = frequency_band_rms(
                neural_residual,
                float(self.config.get("sample_rate_hz", 250.0)),
                float(self.config.get("residual_fwave_band_low_hz", 3.0)),
                float(self.config.get("residual_fwave_band_high_hz", 12.0)),
            )
        morphology_names = (
            "qrs_prominence",
            "qrs_prominence_quantiles",
            "qrs_polarity",
            "extreme_amplitude",
            "ventricular_fwave_ratio",
        )
        if any(weights[name] > 0.0 for name in morphology_names):
            generated_prominence = qrs_prominence_proxy(
                output["ventricular"], qrs_window
            )
            use_target_file = bool(
                self.config.get("use_qrs_morphology_targets", False)
            )
            target_valid = torch.ones_like(
                generated_prominence, dtype=torch.bool
            )
            polarity_target = None
            if use_target_file:
                if "qrs_morphology_target" not in batch:
                    raise RuntimeError(
                        "V5.4.1 morphology losses require "
                        "qrs_morphology_targets.npy. Run "
                        "scripts/prepare_qrs_morphology_targets.py first."
                    )
                morphology_target = batch["qrs_morphology_target"]
                physical_scale = float(
                    self.config.get("amplitude_scale_mv", 1.0)
                )
                real_prominence = (
                    morphology_target[:, 0]
                    / max(physical_scale, 1e-6)
                )
                polarity_target = morphology_target[:, 1]
                target_valid = morphology_target[:, 2] >= 1.0
            else:
                real_prominence = qrs_prominence_proxy(
                    batch["signal"], qrs_window
                )
            generated_extreme = extreme_amplitude_span(output["ecg"])
            real_extreme = extreme_amplitude_span(batch["signal"])
            ventricular_span = extreme_amplitude_span(output["ventricular"])
            fwave_span = extreme_amplitude_span(output["fwave"])
            ventricular_fwave_ratio = (
                ventricular_span / fwave_span.clamp_min(1e-6)
            )
            if bool(target_valid.any()):
                pointwise = F.smooth_l1_loss(
                    generated_prominence[target_valid] / amplitude_scale,
                    real_prominence[target_valid] / amplitude_scale,
                    reduction="none",
                )
                under_weight = max(
                    1.0,
                    float(
                        self.config.get(
                            "qrs_under_amplitude_weight", 1.0
                        )
                    ),
                )
                pointwise_weight = torch.where(
                    generated_prominence[target_valid]
                    < real_prominence[target_valid],
                    pointwise.new_full(pointwise.shape, under_weight),
                    torch.ones_like(pointwise),
                )
                qrs_prominence_loss = (
                    pointwise * pointwise_weight
                ).mean()
                qrs_quantiles_loss = qrs_quantile_loss(
                    generated_prominence[target_valid],
                    real_prominence[target_valid],
                    tuple(
                        float(value)
                        for value in self.config.get(
                            "qrs_distribution_quantiles", [0.10, 0.50, 0.90]
                        )
                    ),
                    amplitude_scale,
                )
                if weights["qrs_polarity"] > 0.0:
                    if polarity_target is None:
                        raise RuntimeError(
                            "qrs_polarity loss requires saved real R-peak targets"
                        )
                    if "ventricular_polarity_logit" not in output:
                        raise RuntimeError(
                            "qrs_polarity loss requires model."
                            "ventricular_polarity_mode=learned"
                        )
                    polarity_logit = output[
                        "ventricular_polarity_logit"
                    ].squeeze(-1)
                    qrs_polarity_loss = F.binary_cross_entropy_with_logits(
                        polarity_logit[target_valid],
                        polarity_target[target_valid],
                    )
            extreme_amplitude_loss = F.smooth_l1_loss(
                generated_extreme / amplitude_scale,
                real_extreme / amplitude_scale,
            )
            ratio_loss = torch.mean(
                (
                    F.relu(ratio_floor - ventricular_fwave_ratio)
                    / ratio_floor
                ).square()
            )
        terms: dict[str, torch.Tensor] = {
            "waveform_l1": F.l1_loss(output["ecg"], batch["signal"]),
            "mrstft": self.stft(output["ecg"], batch["signal"]),
            "kl": kl_divergence(output["morph_mu"], output["morph_logvar"])
            + kl_divergence(output["rhythm_mu"], output["rhythm_logvar"]),
            "fwave_supervision": F.l1_loss(output["fwave"], batch["fwave"]),
            "baseline_smooth": torch.mean(
                torch.abs(
                    output["baseline"][:, :, 2:]
                    - 2.0 * output["baseline"][:, :, 1:-1]
                    + output["baseline"][:, :, :-2]
                )
            ),
            "phase_ode": zero,
            "fwave_ode": zero,
            "rhythm_condition": zero,
            "fwave_condition": zero,
            "rhythm_rmssd": zero,
            "rhythm_pnn50": zero,
            "rhythm_lag1": zero,
            "rhythm_delta_std": zero,
            "qrs_prominence": qrs_prominence_loss,
            "qrs_prominence_quantiles": qrs_quantiles_loss,
            "qrs_polarity": qrs_polarity_loss,
            "extreme_amplitude": extreme_amplitude_loss,
            "ventricular_fwave_ratio": ratio_loss,
            "residual_rms": residual_rms_loss,
            "residual_total_variation": residual_tv_loss,
            "qrs_anchor_consistency": qrs_anchor_loss,
            "residual_fwave_band_rms": residual_fwave_band_loss,
        }

        dynamic_names = (
            "rhythm_rmssd",
            "rhythm_pnn50",
            "rhythm_lag1",
            "rhythm_delta_std",
        )
        if any(weights[name] > 0 for name in dynamic_names):
            if "rhythm_target" not in batch:
                raise RuntimeError(
                    "Rhythm losses require adjacency-preserving rhythm_targets_v2.npy. Run "
                    "scripts/prepare_rhythm_targets.py first."
                )
            if output["beat_rr"].shape[1] < 3:
                raise RuntimeError(
                    "V5 rhythm losses require model.rhythm_mode="
                    "'beatwise_calibrated_integrated' or "
                    "an R-peak-anchored beatwise mode."
                )
            predicted, predicted_pairs = beat_dynamic_features(
                output["beat_rr"], output["beat_mask"]
            )
            target = batch["rhythm_target"]
            if target.ndim != 2 or target.shape[1] != len(RHYTHM_TARGET_NAMES):
                raise RuntimeError(
                    "Legacy rhythm targets do not preserve RR adjacency. Rebuild "
                    "rhythm_targets_v2.npy with scripts/prepare_rhythm_targets.py; "
                    "do not reuse five-column targets for dynamic supervision."
                )
            valid_delta = (target[:, 5] >= 1) & (predicted_pairs >= 1)
            valid_lag = (target[:, 5] >= 2) & (target[:, 6] > 0.5) & (predicted_pairs >= 2)
            terms["rhythm_rmssd"] = _masked_smooth_l1(
                predicted["rmssd_ms"], target[:, 0], valid_delta, 200.0
            )
            terms["rhythm_pnn50"] = _masked_smooth_l1(
                predicted["pnn50"], target[:, 1], valid_delta, 1.0
            )
            terms["rhythm_lag1"] = _masked_smooth_l1(
                predicted["rr_lag1"], target[:, 2], valid_lag, 1.0
            )
            terms["rhythm_delta_std"] = _masked_smooth_l1(
                predicted["delta_rr_std_ms"], target[:, 3], valid_delta, 200.0
            )

        if compute_physics:
            if weights["phase_ode"] > 0:
                if getattr(generator, "rhythm_mode", "independent") in {
                    "integrated",
                    "calibrated_integrated",
                }:
                    delta_time = (batch["time"][:, 1:] - batch["time"][:, :-1]).clamp_min(1e-7)
                    phase_rate = (
                        output["phase"][:, 1:] - output["phase"][:, :-1]
                    ) / delta_time
                    target_phase_rate = math.pi * (
                        output["instantaneous_frequency"][:, 1:]
                        + output["instantaneous_frequency"][:, :-1]
                    )
                else:
                    phase_rate = time_derivative(output["phase"], batch["time"])
                    target_phase_rate = 2.0 * math.pi * output["instantaneous_frequency"]
                terms["phase_ode"] = F.smooth_l1_loss(
                    phase_rate / (2.0 * math.pi), target_phase_rate / (2.0 * math.pi)
                )

            if weights["fwave_ode"] > 0 and output["fwave_phase"].shape[-1] > 0:
                # Summing oscillator phases gives one derivative per time coordinate;
                # compare it to the summed oscillator frequencies.
                fwave_rate_sum = time_derivative(output["fwave_phase"], batch["time"])
                target_sum = 2.0 * math.pi * output["fwave_frequency"].sum(-1, keepdim=True)
                terms["fwave_ode"] = F.smooth_l1_loss(
                    fwave_rate_sum / (2.0 * math.pi), target_sum / (2.0 * math.pi)
                )

            if weights["rhythm_condition"] > 0 or weights["fwave_condition"] > 0:
                decoded = generator.decode_conditions(batch["condition"])
            if weights["rhythm_condition"] > 0:
                target_hr_hz = decoded[:, 0] / 60.0
                predicted_frequency = output["instantaneous_frequency"].squeeze(-1)
                mean_frequency = predicted_frequency.mean(dim=1)
                period = predicted_frequency.clamp_min(1e-3).reciprocal()
                predicted_cv = period.std(dim=1, unbiased=False) / period.mean(dim=1).clamp_min(1e-4)
                target_cv = decoded[:, 1]
                terms["rhythm_condition"] = F.smooth_l1_loss(mean_frequency, target_hr_hz)
                terms["rhythm_condition"] = terms["rhythm_condition"] + F.smooth_l1_loss(
                    predicted_cv, target_cv
                )
            if weights["fwave_condition"] > 0 and output["fwave_frequency"].shape[-1] > 0:
                predicted_fwave = output["fwave_frequency"].mean(dim=(1, 2))
                terms["fwave_condition"] = F.smooth_l1_loss(predicted_fwave, decoded[:, 2])

        total = zero
        for name, value in terms.items():
            total = total + weights[name] * value
        metrics = {name: value.detach() for name, value in terms.items()}
        metrics["total"] = total.detach()
        physical_scale = float(self.config.get("amplitude_scale_mv", 1.0))
        metrics["diagnostic/qrs_prominence_generated_mv"] = (
            generated_prominence.mean().detach() * physical_scale
        )
        metrics["diagnostic/qrs_prominence_real_mv"] = (
            real_prominence.mean().detach() * physical_scale
        )
        metrics["diagnostic/extreme_generated_mv"] = (
            generated_extreme.mean().detach() * physical_scale
        )
        metrics["diagnostic/extreme_real_mv"] = (
            real_extreme.mean().detach() * physical_scale
        )
        metrics["diagnostic/ventricular_fwave_ratio"] = (
            ventricular_fwave_ratio.median().detach()
        )
        metrics.update({f"weight/{name}": output["ecg"].new_tensor(value) for name, value in weights.items()})
        return total, metrics
