from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from af_pinn_gen.data.signal_features import CONDITION_NAMES, DEFAULT_RANGES


class FourierTimeEmbedding(nn.Module):
    def __init__(self, num_features: int, max_frequency: float = 64.0):
        super().__init__()
        frequencies = torch.logspace(0.0, math.log10(max_frequency), num_features)
        self.register_buffer("frequencies", frequencies, persistent=False)

    @property
    def output_dim(self) -> int:
        return 1 + 2 * int(self.frequencies.numel())

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * time * self.frequencies.view(1, 1, -1)
        return torch.cat([time, torch.sin(angles), torch.cos(angles)], dim=-1)


class FiLMResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, context_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(context_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(context).chunk(2, dim=-1)
        h = self.norm(x)
        h = h * (1.0 + 0.1 * scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = F.silu(self.linear1(h))
        h = self.linear2(h)
        return x + h / math.sqrt(2.0)


class ConvFiLMResidualBlock(nn.Module):
    """Dilated convolutional residual block conditioned on the CVAE context."""

    def __init__(self, channels: int, context_dim: int, dilation: int):
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels, affine=False)
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=7,
            padding=3 * dilation,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )
        self.film = nn.Linear(context_dim, channels * 2)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(context).chunk(2, dim=-1)
        h = self.norm(x)
        h = h * (1.0 + 0.1 * scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.silu(self.conv1(h))
        h = self.conv2(h)
        return x + h / math.sqrt(2.0)


class PhaseAnchoredWaveformRefiner(nn.Module):
    """Bounded multiscale residual refiner for local ECG morphology.

    The refiner sees the four physiological components together with sine and
    cosine ventricular phase channels.  Consequently its correction remains
    tied to the hard-calibrated beat schedule instead of learning a second,
    unconstrained rhythm pathway.  The output projection is zero-initialized so
    a newly enabled refiner exactly reproduces the source V5.3 waveform before
    fine-tuning.
    """

    def __init__(
        self,
        context_dim: int,
        channels: int,
        depth: int,
        max_amplitude: float,
    ):
        super().__init__()
        self.max_amplitude = max(0.0, float(max_amplitude))
        self.input_projection = nn.Conv1d(6, channels, kernel_size=7, padding=3)
        dilations = [2 ** (index % 5) for index in range(max(1, int(depth)))]
        self.blocks = nn.ModuleList(
            [
                ConvFiLMResidualBlock(channels, context_dim, dilation)
                for dilation in dilations
            ]
        )
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.output_norm = nn.GroupNorm(groups, channels)
        self.output_projection = nn.Conv1d(channels, 1, kernel_size=7, padding=3)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        components: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.input_projection(components)
        for block in self.blocks:
            hidden = block(hidden, context)
        residual = self.output_projection(F.silu(self.output_norm(hidden)))
        return self.max_amplitude * torch.tanh(residual)


def _condition_bounds(
    ranges: Mapping[str, Sequence[float]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = DEFAULT_RANGES if ranges is None else ranges
    low = torch.tensor([float(source[name][0]) for name in CONDITION_NAMES])
    high = torch.tensor([float(source[name][1]) for name in CONDITION_NAMES])
    return low, high


class AFPhysicsGenerator(nn.Module):
    """Conditional implicit generator with differentiable AF rhythm states.

    The network emits independent phase and frequency fields. Their consistency is
    learned through d(phi)/dt = 2*pi*f, rather than by extracting discrete peaks.
    """

    def __init__(
        self,
        z_morph: int,
        z_rhythm: int,
        condition_dim: int,
        hidden_dim: int = 256,
        depth: int = 6,
        fourier_features: int = 24,
        num_fwave: int = 3,
        output_mode: str = "structured",
        baseline_mode: str = "free",
        fwave_mode: str = "learned",
        rhythm_mode: str = "independent",
        rhythm_smoothing_kernel: int = 1,
        max_rhythm_beats: int = 48,
        min_heart_hz: float = 0.5,
        max_heart_hz: float = 3.67,
        min_fwave_hz: float = 3.0,
        max_fwave_hz: float = 12.0,
        ventricular_gain_max: float = 1.0,
        ventricular_correction_gain_max: float = 1.0,
        ventricular_polarity_mode: str = "fixed_positive",
        ventricular_polarity_temperature: float = 0.5,
        ventricular_fwave_ratio_floor: float = 0.0,
        ventricular_ratio_calibration_max_gain: float = 1.0,
        fwave_amplitude_modulation_depth: float = 0.0,
        fwave_frequency_modulation_hz: float = 0.0,
        fwave_modulation_min_hz: float = 0.05,
        fwave_modulation_max_hz: float = 0.35,
        hard_qrs_calibration_condition_knots_mv: Sequence[float] | None = None,
        hard_qrs_calibration_target_knots_mv: Sequence[float] | None = None,
        hard_qrs_calibration_scale_mv: float = 5.0,
        hard_qrs_calibration_min_gain: float = 0.50,
        hard_qrs_calibration_max_gain: float = 3.0,
        hard_qrs_calibration_baseline_window: int = 101,
        waveform_refiner_channels: int = 0,
        waveform_refiner_depth: int = 5,
        waveform_refiner_max_amplitude: float = 0.0,
        waveform_refiner_qrs_protection_width_cycles: float = 0.0,
        waveform_refiner_qrs_protection_strength: float = 0.0,
        condition_ranges: Mapping[str, Sequence[float]] | None = None,
        rr_hard_calibration: bool = True,
    ):
        super().__init__()
        if output_mode not in {"structured", "free"}:
            raise ValueError("output_mode must be 'structured' or 'free'")
        if baseline_mode not in {"free", "low_frequency"}:
            raise ValueError("baseline_mode must be 'free' or 'low_frequency'")
        if fwave_mode not in {"learned", "centered"}:
            raise ValueError("fwave_mode must be 'learned' or 'centered'")
        if ventricular_polarity_mode not in {"fixed_positive", "learned"}:
            raise ValueError(
                "ventricular_polarity_mode must be 'fixed_positive' or 'learned'"
            )
        if rhythm_mode not in {
            "independent",
            "integrated",
            "calibrated_integrated",
            "beatwise_calibrated_integrated",
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            raise ValueError(
                "rhythm_mode must be 'independent', 'integrated', "
                "'calibrated_integrated', 'beatwise_calibrated_integrated' or "
                "'beatwise_rpeak_calibrated_integrated' or "
                "'beatwise_rpeak_offset_calibrated_integrated'"
            )
        self.z_morph = z_morph
        self.z_rhythm = z_rhythm
        self.num_fwave = num_fwave
        self.output_mode = output_mode
        self.baseline_mode = baseline_mode
        self.fwave_mode = fwave_mode
        self.rhythm_mode = rhythm_mode
        self.rr_hard_calibration = bool(rr_hard_calibration)
        if not self.rr_hard_calibration and rhythm_mode not in {
            "beatwise_calibrated_integrated",
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            raise ValueError("rr_hard_calibration=False requires a beatwise rhythm mode")
        self.max_rhythm_beats = max(8, int(max_rhythm_beats))
        self.rhythm_smoothing_kernel = max(1, int(rhythm_smoothing_kernel))
        if self.rhythm_smoothing_kernel % 2 == 0:
            self.rhythm_smoothing_kernel += 1
        self.min_heart_hz = min_heart_hz
        self.max_heart_hz = max_heart_hz
        self.min_fwave_hz = min_fwave_hz
        self.max_fwave_hz = max_fwave_hz
        self.ventricular_gain_max = max(1.0, float(ventricular_gain_max))
        self.ventricular_correction_gain_max = max(
            1.0, float(ventricular_correction_gain_max)
        )
        self.ventricular_polarity_mode = ventricular_polarity_mode
        self.ventricular_polarity_temperature = max(
            0.05, float(ventricular_polarity_temperature)
        )
        self.ventricular_fwave_ratio_floor = max(
            0.0, float(ventricular_fwave_ratio_floor)
        )
        self.ventricular_ratio_calibration_max_gain = max(
            1.0, float(ventricular_ratio_calibration_max_gain)
        )
        self.fwave_amplitude_modulation_depth = max(
            0.0, float(fwave_amplitude_modulation_depth)
        )
        self.fwave_frequency_modulation_hz = max(
            0.0, float(fwave_frequency_modulation_hz)
        )
        self.fwave_modulation_min_hz = max(0.01, float(fwave_modulation_min_hz))
        self.fwave_modulation_max_hz = max(
            self.fwave_modulation_min_hz,
            float(fwave_modulation_max_hz),
        )
        condition_knots = tuple(
            float(value)
            for value in (hard_qrs_calibration_condition_knots_mv or ())
        )
        target_knots = tuple(
            float(value)
            for value in (hard_qrs_calibration_target_knots_mv or ())
        )
        if bool(condition_knots) != bool(target_knots):
            raise ValueError(
                "Both hard QRS calibration knot sequences must be provided"
            )
        if condition_knots:
            if len(condition_knots) != len(target_knots) or len(condition_knots) < 2:
                raise ValueError(
                    "Hard QRS calibration needs equal knot sequences of length >= 2"
                )
            if any(
                right <= left
                for left, right in zip(condition_knots, condition_knots[1:])
            ):
                raise ValueError(
                    "Hard QRS calibration condition knots must be strictly increasing"
                )
            if any(
                right < left
                for left, right in zip(target_knots, target_knots[1:])
            ):
                raise ValueError(
                    "Hard QRS calibration target knots must be nondecreasing"
                )
            if any(value <= 0.0 for value in target_knots):
                raise ValueError("Hard QRS target prominences must be positive")
        self.hard_qrs_calibration_scale_mv = max(
            1e-6, float(hard_qrs_calibration_scale_mv)
        )
        self.hard_qrs_calibration_min_gain = max(
            1e-3, float(hard_qrs_calibration_min_gain)
        )
        self.hard_qrs_calibration_max_gain = max(
            self.hard_qrs_calibration_min_gain,
            float(hard_qrs_calibration_max_gain),
        )
        self.hard_qrs_calibration_baseline_window = max(
            3, int(hard_qrs_calibration_baseline_window)
        )
        if self.hard_qrs_calibration_baseline_window % 2 == 0:
            self.hard_qrs_calibration_baseline_window += 1
        self.register_buffer(
            "hard_qrs_condition_knots_mv",
            torch.tensor(condition_knots, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "hard_qrs_target_knots_mv",
            torch.tensor(target_knots, dtype=torch.float32),
            persistent=False,
        )
        refiner_channels = max(0, int(waveform_refiner_channels))
        refiner_amplitude = max(0.0, float(waveform_refiner_max_amplitude))
        self.waveform_refiner_qrs_protection_width_cycles = max(
            0.0, float(waveform_refiner_qrs_protection_width_cycles)
        )
        self.waveform_refiner_qrs_protection_strength = min(
            1.0, max(0.0, float(waveform_refiner_qrs_protection_strength))
        )
        if bool(refiner_channels) != bool(refiner_amplitude):
            raise ValueError(
                "waveform_refiner_channels and waveform_refiner_max_amplitude "
                "must either both be positive or both be zero"
            )

        low, high = _condition_bounds(condition_ranges)
        self.register_buffer("condition_low", low)
        self.register_buffer("condition_high", high)

        context_dim = z_morph + z_rhythm + condition_dim
        self.context = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.time_embedding = FourierTimeEmbedding(fourier_features)
        self.input_projection = nn.Linear(self.time_embedding.output_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [FiLMResidualBlock(hidden_dim, hidden_dim) for _ in range(depth)]
        )
        if refiner_channels > 0:
            self.waveform_refiner = PhaseAnchoredWaveformRefiner(
                context_dim=hidden_dim,
                channels=refiner_channels,
                depth=waveform_refiner_depth,
                max_amplitude=refiner_amplitude,
            )

        self.phase_residual = nn.Linear(hidden_dim, 1)
        self.frequency_delta = nn.Linear(hidden_dim, 1)
        if baseline_mode == "free":
            # Retained for loading v1 checkpoints exactly.
            self.baseline_head = nn.Linear(hidden_dim, 1)
        else:
            self.baseline_parameters = nn.Linear(hidden_dim, 6)
        self.free_signal_head = nn.Linear(hidden_dim, 1)
        self.phase_offset = nn.Linear(hidden_dim, 1)
        self.noise_parameters = nn.Linear(hidden_dim, 8)

        if rhythm_mode in {
            "beatwise_calibrated_integrated",
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            beat_hidden = max(64, hidden_dim // 2)
            self.beat_context = nn.Sequential(
                nn.Linear(z_rhythm + condition_dim, beat_hidden),
                nn.SiLU(),
                nn.Linear(beat_hidden, beat_hidden),
                nn.SiLU(),
            )
            self.beat_innovation_head = nn.Linear(beat_hidden, self.max_rhythm_beats)
            nn.init.normal_(self.beat_innovation_head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.beat_innovation_head.bias)
            # A fixed random projection is a reparameterized beat-level innovation
            # source. Unlike the former low-frequency carriers, adjacent columns
            # have no imposed smooth ordering, so prior samples start with genuine
            # beat-to-beat variability even before the learned head is trained.
            projection_generator = torch.Generator().manual_seed(1701)
            projection = torch.randn(
                z_rhythm,
                self.max_rhythm_beats,
                generator=projection_generator,
            ) / math.sqrt(max(z_rhythm, 1))
            self.register_buffer("beat_noise_projection", projection)

        # Q, R, S and T morphology parameters; AF deliberately has no P component.
        self.morphology_parameters = nn.Linear(hidden_dim, 12)
        if self.ventricular_gain_max > 1.0:
            # V5.4 deliberately keeps the learned QRS/T geometry intact.  This
            # zero-initialized scalar adapter can only rescale the complete
            # ventricular component, so it cannot move or widen Q/R/S/T waves.
            self.ventricular_gain_parameters = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.ventricular_gain_parameters.weight)
            nn.init.zeros_(self.ventricular_gain_parameters.bias)
        if self.ventricular_correction_gain_max > 1.0:
            # V5.4.1 starts from a completed V5.4 checkpoint.  This new head can
            # only add a bounded, context-dependent boost, so it cannot erase
            # the amplitude improvements already learned by V5.4.
            self.ventricular_correction_gain_parameters = nn.Linear(
                hidden_dim, 1
            )
            nn.init.zeros_(self.ventricular_correction_gain_parameters.weight)
            nn.init.constant_(
                self.ventricular_correction_gain_parameters.bias, -6.0
            )
        if self.ventricular_polarity_mode == "learned":
            # A straight-through sign is used in forward passes, while this
            # logit receives gradients from the real R-peak polarity target.
            self.ventricular_polarity_parameters = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.ventricular_polarity_parameters.weight)
            nn.init.constant_(self.ventricular_polarity_parameters.bias, 2.0)

        if num_fwave > 0:
            self.fwave_phase_residual = nn.Linear(hidden_dim, num_fwave)
            self.fwave_frequency_delta = nn.Linear(hidden_dim, num_fwave)
            self.fwave_parameters = nn.Linear(hidden_dim, num_fwave * 2)
            if (
                self.fwave_amplitude_modulation_depth > 0.0
                or self.fwave_frequency_modulation_hz > 0.0
            ):
                # Slow modulation parameters: rate, amplitude phase, frequency
                # phase and per-sample modulation strength.  These parameters
                # are isolated from the ventricular rhythm pathway.
                self.fwave_modulation_parameters = nn.Linear(hidden_dim, 4)
                nn.init.normal_(
                    self.fwave_modulation_parameters.weight,
                    mean=0.0,
                    std=0.01,
                )
                nn.init.zeros_(self.fwave_modulation_parameters.bias)

    def decode_conditions(self, condition: torch.Tensor) -> torch.Tensor:
        return condition * (self.condition_high - self.condition_low) + self.condition_low

    @staticmethod
    def _von_mises(phase: torch.Tensor, center: torch.Tensor, concentration: torch.Tensor) -> torch.Tensor:
        return torch.exp(concentration * (torch.cos(phase - center) - 1.0))

    def _ventricular_wave(self, phase: torch.Tensor, context: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        batch = phase.shape[0]
        parameters = self.morphology_parameters(context).view(batch, 3, 4)
        raw_amplitude, raw_shift, raw_width = parameters[:, 0], parameters[:, 1], parameters[:, 2]
        base_amplitude = torch.tensor([-0.18, 1.0, -0.28, 0.34], device=phase.device)
        base_center = torch.tensor([-0.20, 0.0, 0.20, 1.55], device=phase.device)
        base_concentration = torch.tensor([90.0, 150.0, 100.0, 12.0], device=phase.device)

        decoded = self.decode_conditions(condition)
        amplitude_scale = (decoded[:, 3:4] / 5.0).clamp(0.02, 1.5)
        amplitudes = base_amplitude.unsqueeze(0) * amplitude_scale * (1.0 + 0.25 * torch.tanh(raw_amplitude))
        centers = base_center.unsqueeze(0) + 0.12 * torch.tanh(raw_shift)
        if self.rhythm_mode in {
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            # In V5.2, phase zero is the physiological R-event anchor. Leaving
            # the R center at a learned offset would turn each detected RR into
            # a weighted average of two adjacent, unequal beat intervals. That
            # attenuates RMSSD/SDNN and creates artificial positive lag-1.
            centers = torch.cat(
                [centers[:, :1], torch.zeros_like(centers[:, 1:2]), centers[:, 2:]],
                dim=1,
            )
        concentration = base_concentration.unsqueeze(0) * torch.exp(0.25 * torch.tanh(raw_width))
        components = self._von_mises(
            phase.expand(-1, -1, 4), centers.unsqueeze(1), concentration.unsqueeze(1)
        )
        return torch.sum(components * amplitudes.unsqueeze(1), dim=-1, keepdim=True)

    def _fibrillatory_wave(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        time: torch.Tensor,
        target_fwave: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden.shape
        if self.num_fwave == 0:
            empty = hidden.new_zeros(batch, length, 0)
            return hidden.new_zeros(batch, length, 1), empty, empty

        offsets = torch.linspace(-0.8, 0.8, self.num_fwave, device=hidden.device).view(1, 1, -1)
        base_frequencies = (target_fwave.unsqueeze(-1) + offsets).clamp(
            self.min_fwave_hz, self.max_fwave_hz
        )
        parameters = self.fwave_parameters(context).view(batch, 2, self.num_fwave)
        phase_offset = math.pi * torch.tanh(parameters[:, 0]).unsqueeze(1)
        if self.fwave_mode == "centered":
            # The condition denotes the dominant frequency. Keep the central
            # oscillator dominant and make its physical frequency exact.  This
            # prevents a high-frequency neural phase residual from moving the
            # measured spectral peak away from the requested condition.
            frequency = base_frequencies.expand(-1, length, -1)
            phase = phase_offset + 2.0 * math.pi * base_frequencies * time
            prior = torch.exp(-4.0 * torch.abs(offsets.squeeze(0).squeeze(0)))
            modulation = torch.exp(0.25 * torch.tanh(parameters[:, 1]))
            weights = prior.unsqueeze(0) * modulation
            weights = (weights / weights.sum(dim=-1, keepdim=True)).unsqueeze(1)
            total_amplitude = 0.03 * torch.sigmoid(parameters[:, 1].mean(dim=-1, keepdim=True))
            amplitudes = total_amplitude.unsqueeze(1)
        else:
            frequency = (
                base_frequencies
                + 0.8 * torch.tanh(self.fwave_frequency_delta(hidden))
            ).clamp(self.min_fwave_hz, self.max_fwave_hz)
            phase = (
                phase_offset
                + 2.0 * math.pi * base_frequencies * time
                + 0.8 * torch.tanh(self.fwave_phase_residual(hidden))
            )
            amplitudes = 0.025 * torch.sigmoid(parameters[:, 1]).unsqueeze(1)
            weights = torch.softmax(parameters[:, 1], dim=-1).unsqueeze(1)

        amplitude_envelope: torch.Tensor | float = 1.0
        if hasattr(self, "fwave_modulation_parameters"):
            modulation_parameters = self.fwave_modulation_parameters(context)
            modulation_rate = self.fwave_modulation_min_hz + (
                self.fwave_modulation_max_hz - self.fwave_modulation_min_hz
            ) * torch.sigmoid(modulation_parameters[:, 0:1])
            amplitude_phase = math.pi * torch.tanh(
                modulation_parameters[:, 1:2]
            )
            frequency_phase = math.pi * torch.tanh(
                modulation_parameters[:, 2:3]
            )
            modulation_strength = 0.5 + 0.5 * torch.sigmoid(
                modulation_parameters[:, 3:4]
            )
            modulation_rate = modulation_rate.unsqueeze(1)
            amplitude_phase = amplitude_phase.unsqueeze(1)
            frequency_phase = frequency_phase.unsqueeze(1)
            modulation_strength = modulation_strength.unsqueeze(1)

            amplitude_angle = (
                2.0 * math.pi * modulation_rate * time + amplitude_phase
            )
            amplitude_envelope = 1.0 + (
                self.fwave_amplitude_modulation_depth
                * modulation_strength
                * torch.sin(amplitude_angle)
            )

            if self.fwave_frequency_modulation_hz > 0.0:
                frequency_angle = (
                    2.0 * math.pi * modulation_rate * time + frequency_phase
                )
                requested_deviation = (
                    self.fwave_frequency_modulation_hz * modulation_strength
                )
                boundary_room = torch.minimum(
                    base_frequencies - self.min_fwave_hz,
                    self.max_fwave_hz - base_frequencies,
                ).clamp_min(0.0)
                deviation_amplitude = torch.minimum(
                    requested_deviation, boundary_room
                )
                frequency_deviation = (
                    deviation_amplitude * torch.cos(frequency_angle)
                )
                phase_deviation = (
                    deviation_amplitude
                    / modulation_rate.clamp_min(1e-4)
                    * torch.sin(frequency_angle)
                )
                phase = phase + phase_deviation
                frequency = frequency + frequency_deviation

        fwave = torch.sum(
            amplitudes * weights * amplitude_envelope * torch.sin(phase),
            dim=-1,
            keepdim=True,
        )
        return fwave, phase, frequency

    def _calibrate_ventricular_amplitude(
        self,
        ventricular: torch.Tensor,
        fwave: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply a morphology-preserving gain and a V/F amplitude floor.

        The gain is constant over time for each window, so QRS/T locations and
        widths are unchanged.  The ratio floor is detached before rescaling: it
        acts as a hard inference calibration while the trainable adapter still
        receives useful gradients from morphology amplitude losses.
        """
        batch = ventricular.shape[0]
        gain = ventricular.new_ones(batch, 1, 1)
        if hasattr(self, "ventricular_gain_parameters"):
            maximum_log_gain = math.log(self.ventricular_gain_max)
            learned_log_gain = maximum_log_gain * torch.tanh(
                self.ventricular_gain_parameters(context)
            )
            gain = torch.exp(learned_log_gain).unsqueeze(1)
            ventricular = ventricular * gain

        correction_gain = ventricular.new_ones(batch, 1, 1)
        if hasattr(self, "ventricular_correction_gain_parameters"):
            raw_correction = self.ventricular_correction_gain_parameters(
                context
            )
            correction_gain = 1.0 + (
                self.ventricular_correction_gain_max - 1.0
            ) * torch.sigmoid(raw_correction).unsqueeze(1)
            ventricular = ventricular * correction_gain
            gain = gain * correction_gain

        polarity_logit = ventricular.new_full((batch, 1), 20.0)
        polarity = ventricular.new_ones(batch, 1, 1)
        if hasattr(self, "ventricular_polarity_parameters"):
            polarity_logit = self.ventricular_polarity_parameters(context)
            soft_polarity = torch.tanh(
                polarity_logit / self.ventricular_polarity_temperature
            )
            hard_polarity = torch.where(
                polarity_logit >= 0.0,
                torch.ones_like(polarity_logit),
                -torch.ones_like(polarity_logit),
            )
            straight_through = (
                hard_polarity.detach()
                - soft_polarity.detach()
                + soft_polarity
            )
            polarity = straight_through.unsqueeze(1)
            ventricular = ventricular * polarity

        if self.ventricular_fwave_ratio_floor > 0.0:
            ventricular_span = (
                ventricular.amax(dim=1, keepdim=True)
                - ventricular.amin(dim=1, keepdim=True)
            )
            fwave_span = (
                fwave.amax(dim=1, keepdim=True)
                - fwave.amin(dim=1, keepdim=True)
            )
            current_ratio = ventricular_span / fwave_span.clamp_min(1e-6)
            ratio_gain = (
                self.ventricular_fwave_ratio_floor
                / current_ratio.clamp_min(1e-6)
            ).clamp(1.0, self.ventricular_ratio_calibration_max_gain)
            ratio_gain = ratio_gain.detach()
            ventricular = ventricular * ratio_gain
            gain = gain * ratio_gain
        return ventricular, gain, polarity, polarity_logit

    @staticmethod
    def _linear_interpolate(
        values: torch.Tensor,
        x_knots: torch.Tensor,
        y_knots: torch.Tensor,
    ) -> torch.Tensor:
        values = values.clamp(x_knots[0], x_knots[-1])
        upper = torch.searchsorted(x_knots, values, right=True).clamp(
            1, x_knots.numel() - 1
        )
        lower = upper - 1
        x0, x1 = x_knots[lower], x_knots[upper]
        y0, y1 = y_knots[lower], y_knots[upper]
        fraction = (values - x0) / (x1 - x0).clamp_min(1e-8)
        return y0 + fraction * (y1 - y0)

    def _hard_calibrate_qrs_prominence(
        self,
        ventricular: torch.Tensor,
        decoded_condition: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply bounded training-derived QRS calibration without new weights.

        The target is interpolated from a monotone fit made on LTAFDB training
        annotations.  The gain is detached and constant over time, preserving
        QRS/T geometry, beat times, instantaneous frequency and phase exactly.
        """

        batch = ventricular.shape[0]
        hard_gain = ventricular.new_ones(batch, 1, 1)
        target_prominence_mv = ventricular.new_zeros(batch, 1)
        if self.hard_qrs_condition_knots_mv.numel() == 0:
            return ventricular, hard_gain, target_prominence_mv

        amplitude_index = CONDITION_NAMES.index("amplitude_mv")
        target_prominence_mv = self._linear_interpolate(
            decoded_condition[:, amplitude_index],
            self.hard_qrs_condition_knots_mv,
            self.hard_qrs_target_knots_mv,
        ).unsqueeze(1)

        # Match the differentiable training proxy: remove a robust local
        # baseline, then contrast sparse absolute deflections with background.
        channel_first = ventricular.transpose(1, 2)
        kernel = min(
            self.hard_qrs_calibration_baseline_window,
            int(channel_first.shape[-1]),
        )
        if kernel % 2 == 0:
            kernel = max(1, kernel - 1)
        if kernel > 1:
            padded = F.pad(
                channel_first,
                (kernel // 2, kernel // 2),
                mode="reflect",
            )
            baseline = F.avg_pool1d(
                padded,
                kernel_size=kernel,
                stride=1,
            )
        else:
            baseline = torch.zeros_like(channel_first)
        absolute = (channel_first - baseline).abs().float()
        current = (
            torch.quantile(absolute, 0.995, dim=-1)
            - torch.quantile(absolute, 0.50, dim=-1)
        ).clamp_min(1e-6)
        target_scaled = target_prominence_mv / self.hard_qrs_calibration_scale_mv
        raw_gain = target_scaled / current
        hard_gain = raw_gain.clamp(
            self.hard_qrs_calibration_min_gain,
            self.hard_qrs_calibration_max_gain,
        ).detach().unsqueeze(1)
        return ventricular * hard_gain, hard_gain, target_prominence_mv

    def _baseline_wander(self, context: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if self.baseline_mode == "free":
            raise RuntimeError("free baseline must be evaluated from the time-dependent hidden state")
        parameters = self.baseline_parameters(context).view(context.shape[0], 2, 3)
        amplitudes = 0.02 * torch.sigmoid(parameters[:, :, 0]).unsqueeze(1)
        frequencies = (0.05 + 0.45 * torch.sigmoid(parameters[:, :, 1])).unsqueeze(1)
        phases = (math.pi * torch.tanh(parameters[:, :, 2])).unsqueeze(1)
        return torch.sum(
            amplitudes * torch.sin(2.0 * math.pi * frequencies * time + phases),
            dim=-1,
            keepdim=True,
        )

    def _smooth_rhythm(self, value: torch.Tensor) -> torch.Tensor:
        kernel = self.rhythm_smoothing_kernel
        if kernel <= 1 or value.shape[1] <= kernel:
            return value
        channel_first = value.transpose(1, 2)
        padded = F.pad(channel_first, (kernel // 2, kernel // 2), mode="reflect")
        return F.avg_pool1d(padded, kernel_size=kernel, stride=1).transpose(1, 2)

    def _calibrated_frequency(
        self,
        rhythm_shape: torch.Tensor,
        base_hz: torch.Tensor,
        target_rr_cv: torch.Tensor,
    ) -> torch.Tensor:
        """Map a learned smooth rhythm shape to requested mean HR and period CV.

        A per-sample log-period scale is found by bisection.  Normalizing the
        reciprocal period then fixes mean instantaneous frequency to ``base_hz``.
        This makes prior samples obey the conditions even when their latent codes
        are outside the encoder posterior seen during reconstruction training.
        """
        centered = rhythm_shape - rhythm_shape.mean(dim=1, keepdim=True)
        standardized = centered / centered.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        standardized = standardized.clamp(-4.0, 4.0)
        standardized = standardized - standardized.mean(dim=1, keepdim=True)
        target_rr_cv = target_rr_cv.clamp(0.0, 0.80)

        lower = torch.zeros_like(target_rr_cv)
        upper = torch.full_like(target_rr_cv, 2.0)
        for _ in range(14):
            scale = 0.5 * (lower + upper)
            period_shape = torch.exp(scale * standardized)
            period_cv = period_shape.std(dim=1, keepdim=True, unbiased=False) / period_shape.mean(
                dim=1, keepdim=True
            ).clamp_min(1e-6)
            lower = torch.where(period_cv < target_rr_cv, scale, lower)
            upper = torch.where(period_cv < target_rr_cv, upper, scale)

        scale = 0.5 * (lower + upper)
        period_shape = torch.exp(scale * standardized)
        frequency_shape = period_shape.reciprocal()
        frequency = base_hz * frequency_shape / frequency_shape.mean(
            dim=1, keepdim=True
        ).clamp_min(1e-6)

        # Alternating projection keeps feasible conditions within physiological
        # bounds while restoring the requested mean after clipping.
        for _ in range(3):
            frequency = frequency.clamp(self.min_heart_hz, self.max_heart_hz)
            frequency = frequency * base_hz / frequency.mean(
                dim=1, keepdim=True
            ).clamp_min(1e-6)
        return frequency.clamp(self.min_heart_hz, self.max_heart_hz)

    def _calibrated_beat_intervals(
        self,
        innovations: torch.Tensor,
        base_hz: torch.Tensor,
        target_rr_cv: torch.Tensor,
        calibration_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calibrate positive beat intervals to requested mean RR and RR-CV."""
        weight = (
            torch.ones_like(innovations)
            if calibration_mask is None
            else calibration_mask.to(innovations.dtype)
        )
        count = weight.sum(dim=1, keepdim=True).clamp_min(1.0)

        def weighted_mean(value: torch.Tensor) -> torch.Tensor:
            return (value * weight).sum(dim=1, keepdim=True) / count

        centered = innovations - weighted_mean(innovations)
        standard_deviation = torch.sqrt(
            weighted_mean(centered.square()) + 1e-8
        )
        standardized = centered / standard_deviation.clamp_min(1e-4)
        standardized = standardized.clamp(-4.0, 4.0)
        standardized = standardized - weighted_mean(standardized)
        target_rr_cv = target_rr_cv.clamp(0.0, 0.80)

        lower = torch.zeros_like(target_rr_cv)
        upper = torch.full_like(target_rr_cv, 3.0)
        for _ in range(16):
            scale = 0.5 * (lower + upper)
            rr_shape = torch.exp(scale * standardized)
            shape_mean = weighted_mean(rr_shape)
            shape_std = torch.sqrt(
                weighted_mean((rr_shape - shape_mean).square()) + 1e-8
            )
            rr_cv = shape_std / shape_mean.clamp_min(1e-6)
            lower = torch.where(rr_cv < target_rr_cv, scale, lower)
            upper = torch.where(rr_cv < target_rr_cv, upper, scale)

        rr_shape = torch.exp(0.5 * (lower + upper) * standardized)
        target_mean_rr = base_hz.clamp_min(1e-4).reciprocal()
        rr = target_mean_rr * rr_shape / weighted_mean(rr_shape).clamp_min(1e-6)
        minimum_rr = 1.0 / max(self.max_heart_hz, 1e-4)
        maximum_rr = 1.0 / max(self.min_heart_hz, 1e-4)
        for _ in range(8):
            rr = rr.clamp(minimum_rr, maximum_rr)
            rr = rr * target_mean_rr / weighted_mean(rr).clamp_min(1e-6)
        return rr

    @staticmethod
    def _beatwise_phase_frequency(
        beat_rr: torch.Tensor,
        time: torch.Tensor,
        start_fraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map cumulative RR knots to an a.e.-differentiable monotone phase.

        Between consecutive beat times the frequency is constant and phase is
        linear, so every 2*pi crossing follows the calibrated beat schedule.
        ``searchsorted`` selects an interval while gradients flow through its RR
        value and cumulative start time.
        """
        relative_starts = torch.cat(
            [torch.zeros_like(beat_rr[:, :1]), torch.cumsum(beat_rr[:, :-1], dim=1)],
            dim=1,
        )
        if start_fraction is None:
            start_delay = torch.zeros_like(beat_rr[:, :1])
        else:
            # R_0 is randomly positioned inside the first RR interval.  This
            # changes only the crop origin; every subsequent R-to-R distance is
            # still exactly one calibrated beat_rr value.
            start_delay = start_fraction.clamp(0.0, 1.0 - 1e-6) * beat_rr[:, :1]
        starts = relative_starts + start_delay
        query = time.squeeze(-1).contiguous()
        index = torch.searchsorted(starts[:, 1:].contiguous(), query, right=True)
        index = index.clamp(0, beat_rr.shape[1] - 1)
        interval_start = starts.gather(1, index)
        interval_rr = beat_rr.gather(1, index)
        # Before the first in-window R event, the coordinate is negative rather
        # than clamped flat.  It reaches exactly zero at the first R peak.
        within_beat = ((query - interval_start) / interval_rr.clamp_min(1e-6)).clamp(-1.0, 1.0)
        beat_coordinate = index.to(query.dtype) + within_beat
        frequency = interval_rr.reciprocal()
        duration = query[:, -1:] + (query[:, -1:] - query[:, -2:-1]).clamp_min(1e-6)
        # Only complete RR intervals correspond to two observable R peaks inside
        # the window and therefore belong in short-window dynamics losses.
        beat_mask = (starts >= 0.0) & ((starts + beat_rr) <= duration)
        return beat_coordinate.unsqueeze(-1), frequency.unsqueeze(-1), beat_mask

    def _beatwise_rhythm(
        self,
        z_rhythm: torch.Tensor,
        condition: torch.Tensor,
        time: torch.Tensor,
        base_hz: torch.Tensor,
        target_rr_cv: torch.Tensor,
        start_fraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        beat_context = self.beat_context(torch.cat([z_rhythm, condition], dim=-1))
        learned = self.beat_innovation_head(beat_context)
        prior_innovation = z_rhythm @ self.beat_noise_projection
        innovations = learned + prior_innovation
        if not self.rr_hard_calibration:
            # Fixed 1-second log-RR reference; no target mean/CV normalization,
            # bisection, or active-window feedback. Conditions still reach the
            # learned head and the unchanged soft losses. Clamp only enforces
            # the same safety bounds as the full generator.
            minimum_rr = 1.0 / max(self.max_heart_hz, 1e-4)
            maximum_rr = 1.0 / max(self.min_heart_hz, 1e-4)
            beat_rr = torch.exp(innovations.clamp(math.log(minimum_rr), math.log(maximum_rr)))
            beat_coordinate, frequency, beat_mask = self._beatwise_phase_frequency(
                beat_rr, time, start_fraction
            )
            return frequency, beat_rr, beat_mask, beat_coordinate
        beat_rr = self._calibrated_beat_intervals(
            innovations,
            base_hz.squeeze(-1),
            target_rr_cv.squeeze(-1),
        )
        # Re-estimate which intervals occur inside this ten-second window and
        # recalibrate on that active subset. This limits finite-window drift in
        # measured HR/RR-CV without imposing smooth temporal ordering.
        for _ in range(5):
            _, _, beat_mask = self._beatwise_phase_frequency(
                beat_rr, time, start_fraction
            )
            beat_rr = self._calibrated_beat_intervals(
                innovations,
                base_hz.squeeze(-1),
                target_rr_cv.squeeze(-1),
                beat_mask,
            )
        beat_coordinate, frequency, beat_mask = self._beatwise_phase_frequency(
            beat_rr, time, start_fraction
        )
        return frequency, beat_rr, beat_mask, beat_coordinate

    def _measurement_noise(
        self,
        context: torch.Tensor,
        time: torch.Tensor,
        decoded_condition: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable narrow-band measurement noise with condition-set RMS."""
        parameters = self.noise_parameters(context).view(context.shape[0], 2, 4)
        phase_offsets = math.pi * torch.tanh(parameters[:, 0]).unsqueeze(1)
        weights = torch.softmax(parameters[:, 1], dim=-1).unsqueeze(1)
        frequencies = torch.tensor([35.0, 38.0, 41.0, 44.0], device=time.device).view(1, 1, 4)
        raw = torch.sum(
            weights * torch.sin(2.0 * math.pi * frequencies * time + phase_offsets),
            dim=-1,
            keepdim=True,
        )
        raw = raw / torch.sqrt(torch.mean(raw.square(), dim=1, keepdim=True) + 1e-6)
        scale_mv = self.condition_high[3].clamp_min(1e-6)
        target_rms = (decoded_condition[:, 4:5] / scale_mv).unsqueeze(1)
        return target_rms * raw

    def forward(
        self,
        time: torch.Tensor,
        z_morph: torch.Tensor,
        z_rhythm: torch.Tensor,
        condition: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if time.ndim != 3 or time.shape[-1] != 1:
            raise ValueError("time must have shape [batch, samples, 1]")
        context = self.context(torch.cat([z_morph, z_rhythm, condition], dim=-1))
        hidden = self.input_projection(self.time_embedding(time))
        for block in self.blocks:
            hidden = block(hidden, context)

        decoded = self.decode_conditions(condition)
        base_hz = (decoded[:, 0:1] / 60.0).unsqueeze(1)
        normalized_rr_cv = condition[:, 1:2].unsqueeze(1)
        phase_offset_unit = torch.tanh(self.phase_offset(context))
        initial_phase = math.pi * phase_offset_unit.unsqueeze(1)
        beat_rr = hidden.new_zeros(hidden.shape[0], 0)
        beat_mask = torch.zeros(
            hidden.shape[0], 0, dtype=torch.bool, device=hidden.device
        )
        beat_coordinate = None
        beat_start_fraction = hidden.new_zeros(hidden.shape[0], 1)
        beat_start_delay = hidden.new_zeros(hidden.shape[0], 1)
        rhythm_delta = self._smooth_rhythm(torch.tanh(self.frequency_delta(hidden)))
        if self.rhythm_mode in {
            "beatwise_calibrated_integrated",
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            if self.rhythm_mode == "beatwise_rpeak_offset_calibrated_integrated":
                # The standard-normal CDF maps the first rhythm latent to a
                # uniform crop phase under prior sampling.  Unlike a learned
                # offset head, this cannot collapse to one preferred boundary.
                beat_start_fraction = 0.5 * (
                    1.0 + torch.erf(z_rhythm[:, :1] / math.sqrt(2.0))
                )
            target_rr_cv = decoded[:, 1:2].unsqueeze(1)
            instantaneous_frequency, beat_rr, beat_mask, beat_coordinate = self._beatwise_rhythm(
                z_rhythm,
                condition,
                time,
                base_hz,
                target_rr_cv,
                beat_start_fraction
                if self.rhythm_mode == "beatwise_rpeak_offset_calibrated_integrated"
                else None,
            )
            beat_start_delay = beat_start_fraction * beat_rr[:, :1]
        elif self.rhythm_mode == "calibrated_integrated":
            # A trained frequency head can be constant for some prior samples.
            # Add a small, context-shifted low-frequency carrier so calibration
            # always has a non-degenerate shape from which to create RR variation.
            carrier = torch.sin(2.0 * math.pi * 0.11 * time + initial_phase)
            carrier = carrier + 0.5 * torch.sin(
                2.0 * math.pi * 0.23 * time - 0.7 * initial_phase
            )
            rhythm_delta = rhythm_delta + 0.05 * carrier
            target_rr_cv = decoded[:, 1:2].unsqueeze(1)
            instantaneous_frequency = self._calibrated_frequency(
                rhythm_delta, base_hz, target_rr_cv
            )
        else:
            instantaneous_frequency = (
                base_hz * (1.0 + 1.20 * normalized_rr_cv * rhythm_delta)
            ).clamp(self.min_heart_hz, self.max_heart_hz)
        if self.rhythm_mode in {
            "beatwise_rpeak_calibrated_integrated",
            "beatwise_rpeak_offset_calibrated_integrated",
        }:
            # Cumulative RR knots are R-peak times. Integer beat coordinates
            # therefore map to phase zero modulo 2*pi; no free initial phase is
            # allowed to mix adjacent RR intervals.
            phase = 2.0 * math.pi * beat_coordinate
        elif self.rhythm_mode == "beatwise_calibrated_integrated":
            phase = initial_phase + 2.0 * math.pi * beat_coordinate
        elif self.rhythm_mode in {
            "integrated",
            "calibrated_integrated",
        }:
            # Hard ODE constraint: phi(t) is obtained from the learned positive
            # instantaneous frequency rather than predicted independently.
            # Trapezoidal integration keeps the operation differentiable.
            delta_time = time[:, 1:] - time[:, :-1]
            average_frequency = 0.5 * (
                instantaneous_frequency[:, 1:] + instantaneous_frequency[:, :-1]
            )
            increments = 2.0 * math.pi * average_frequency * delta_time
            integrated = torch.cat(
                [torch.zeros_like(initial_phase), torch.cumsum(increments, dim=1)],
                dim=1,
            )
            phase = initial_phase + integrated
        else:
            phase = (
                initial_phase
                + 2.0 * math.pi * base_hz * time
                + 2.5 * torch.tanh(self.phase_residual(hidden))
            )

        ventricular = self._ventricular_wave(phase, context, condition)
        target_fwave = decoded[:, 2:3]
        fwave, fwave_phase, fwave_frequency = self._fibrillatory_wave(
            hidden, context, time, target_fwave
        )
        (
            ventricular,
            ventricular_gain,
            ventricular_polarity,
            ventricular_polarity_logit,
        ) = self._calibrate_ventricular_amplitude(ventricular, fwave, context)
        (
            ventricular,
            hard_qrs_gain,
            target_qrs_prominence_mv,
        ) = self._hard_calibrate_qrs_prominence(ventricular, decoded)
        ventricular_gain = ventricular_gain * hard_qrs_gain
        baseline = (
            0.05 * torch.tanh(self.baseline_head(hidden))
            if self.baseline_mode == "free"
            else self._baseline_wander(context, time)
        )
        noise = self._measurement_noise(context, time, decoded)
        structured = ventricular + fwave + baseline + noise
        neural_residual = torch.zeros_like(structured)
        refiner_gate = torch.ones_like(structured)
        if hasattr(self, "waveform_refiner"):
            refiner_input = torch.cat(
                [
                    ventricular,
                    fwave,
                    baseline,
                    noise,
                    torch.sin(phase),
                    torch.cos(phase),
                ],
                dim=-1,
            ).transpose(1, 2)
            raw_neural_residual = self.waveform_refiner(
                refiner_input, context
            ).transpose(1, 2)
            width = self.waveform_refiner_qrs_protection_width_cycles
            strength = self.waveform_refiner_qrs_protection_strength
            if width > 0.0 and strength > 0.0:
                # Circular phase distance is zero at every hard-calibrated
                # R-peak.  A smoothstep gate suppresses the learned correction
                # through the protected QRS neighbourhood and reaches one at
                # the configured beat-relative boundary.
                phase_distance_cycles = torch.abs(
                    torch.atan2(torch.sin(phase), torch.cos(phase))
                ) / (2.0 * math.pi)
                normalized_distance = torch.clamp(
                    phase_distance_cycles / width, 0.0, 1.0
                )
                smoothstep = normalized_distance.square() * (
                    3.0 - 2.0 * normalized_distance
                )
                refiner_gate = 1.0 - strength * (1.0 - smoothstep)
            neural_residual = raw_neural_residual * refiner_gate
        ecg = (
            structured + neural_residual
            if self.output_mode == "structured"
            else torch.tanh(self.free_signal_head(hidden))
        )

        def channel_first(value: torch.Tensor) -> torch.Tensor:
            return value.transpose(1, 2).contiguous()

        return {
            "ecg": channel_first(ecg),
            "ventricular": channel_first(ventricular),
            "fwave": channel_first(fwave),
            "baseline": channel_first(baseline),
            "noise": channel_first(noise),
            "structured_ecg": channel_first(structured),
            "neural_residual": channel_first(neural_residual),
            "refiner_gate": channel_first(refiner_gate),
            "phase": phase,
            "instantaneous_frequency": instantaneous_frequency,
            "fwave_phase": fwave_phase,
            "fwave_frequency": fwave_frequency,
            "beat_rr": beat_rr,
            "beat_mask": beat_mask,
            "beat_start_delay": beat_start_delay,
            "ventricular_gain": ventricular_gain,
            "hard_qrs_gain": hard_qrs_gain,
            "target_qrs_prominence_mv": target_qrs_prominence_mv,
            "ventricular_polarity": ventricular_polarity,
            "ventricular_polarity_logit": ventricular_polarity_logit,
        }

