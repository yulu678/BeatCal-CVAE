from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .encoder import ECGEncoder
from .generator import AFPhysicsGenerator


class ConditionalVAEPINN(nn.Module):
    def __init__(
        self,
        model_config: Mapping[str, Any],
        condition_ranges: Mapping[str, Sequence[float]] | None = None,
    ):
        super().__init__()
        config = dict(model_config)
        self.z_morph = int(config["z_morph"])
        self.z_rhythm = int(config["z_rhythm"])
        condition_dim = int(config["condition_dim"])
        self.encoder = ECGEncoder(condition_dim, self.z_morph, self.z_rhythm)
        self.generator = AFPhysicsGenerator(
            z_morph=self.z_morph,
            z_rhythm=self.z_rhythm,
            condition_dim=condition_dim,
            hidden_dim=int(config.get("hidden_dim", 256)),
            depth=int(config.get("depth", 6)),
            fourier_features=int(config.get("fourier_features", 24)),
            num_fwave=int(config.get("num_fwave", 3)),
            output_mode=str(config.get("output_mode", "structured")),
            baseline_mode=str(config.get("baseline_mode", "free")),
            fwave_mode=str(config.get("fwave_mode", "learned")),
            rhythm_mode=str(config.get("rhythm_mode", "independent")),
            rr_hard_calibration=bool(config.get("rr_hard_calibration", True)),
            rhythm_smoothing_kernel=int(config.get("rhythm_smoothing_kernel", 1)),
            max_rhythm_beats=int(config.get("max_rhythm_beats", 48)),
            min_heart_hz=float(config.get("min_heart_hz", 0.5)),
            max_heart_hz=float(config.get("max_heart_hz", 3.67)),
            min_fwave_hz=float(config.get("min_fwave_hz", 3.0)),
            max_fwave_hz=float(config.get("max_fwave_hz", 12.0)),
            ventricular_gain_max=float(config.get("ventricular_gain_max", 1.0)),
            ventricular_correction_gain_max=float(
                config.get("ventricular_correction_gain_max", 1.0)
            ),
            ventricular_polarity_mode=str(
                config.get("ventricular_polarity_mode", "fixed_positive")
            ),
            ventricular_polarity_temperature=float(
                config.get("ventricular_polarity_temperature", 0.5)
            ),
            ventricular_fwave_ratio_floor=float(
                config.get("ventricular_fwave_ratio_floor", 0.0)
            ),
            ventricular_ratio_calibration_max_gain=float(
                config.get("ventricular_ratio_calibration_max_gain", 1.0)
            ),
            fwave_amplitude_modulation_depth=float(
                config.get("fwave_amplitude_modulation_depth", 0.0)
            ),
            fwave_frequency_modulation_hz=float(
                config.get("fwave_frequency_modulation_hz", 0.0)
            ),
            fwave_modulation_min_hz=float(
                config.get("fwave_modulation_min_hz", 0.05)
            ),
            fwave_modulation_max_hz=float(
                config.get("fwave_modulation_max_hz", 0.35)
            ),
            hard_qrs_calibration_condition_knots_mv=config.get(
                "hard_qrs_calibration_condition_knots_mv"
            ),
            hard_qrs_calibration_target_knots_mv=config.get(
                "hard_qrs_calibration_target_knots_mv"
            ),
            hard_qrs_calibration_scale_mv=float(
                config.get("hard_qrs_calibration_scale_mv", 5.0)
            ),
            hard_qrs_calibration_min_gain=float(
                config.get("hard_qrs_calibration_min_gain", 0.50)
            ),
            hard_qrs_calibration_max_gain=float(
                config.get("hard_qrs_calibration_max_gain", 3.0)
            ),
            hard_qrs_calibration_baseline_window=int(
                config.get("hard_qrs_calibration_baseline_window", 101)
            ),
            waveform_refiner_channels=int(
                config.get("waveform_refiner_channels", 0)
            ),
            waveform_refiner_depth=int(
                config.get("waveform_refiner_depth", 5)
            ),
            waveform_refiner_max_amplitude=float(
                config.get("waveform_refiner_max_amplitude", 0.0)
            ),
            waveform_refiner_qrs_protection_width_cycles=float(
                config.get(
                    "waveform_refiner_qrs_protection_width_cycles", 0.0
                )
            ),
            waveform_refiner_qrs_protection_strength=float(
                config.get("waveform_refiner_qrs_protection_strength", 0.0)
            ),
            condition_ranges=condition_ranges,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(
        self,
        signal: torch.Tensor,
        time: torch.Tensor,
        condition: torch.Tensor,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        posterior = self.encoder(signal, condition)
        if deterministic:
            z_morph = posterior["morph_mu"]
            z_rhythm = posterior["rhythm_mu"]
        else:
            z_morph = self.reparameterize(posterior["morph_mu"], posterior["morph_logvar"])
            z_rhythm = self.reparameterize(posterior["rhythm_mu"], posterior["rhythm_logvar"])
        output = self.generator(time, z_morph, z_rhythm, condition)
        return {**output, **posterior, "z_morph": z_morph, "z_rhythm": z_rhythm}

    def sample(
        self,
        time: torch.Tensor,
        condition: torch.Tensor,
        z_morph: torch.Tensor | None = None,
        z_rhythm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = condition.shape[0]
        if z_morph is None:
            z_morph = torch.randn(batch, self.z_morph, device=condition.device)
        if z_rhythm is None:
            z_rhythm = torch.randn(batch, self.z_rhythm, device=condition.device)
        return self.generator(time, z_morph, z_rhythm, condition)
