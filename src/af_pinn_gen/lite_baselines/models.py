from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


ROOT = Path(__file__).resolve().parent
LABELS = {
    "ecgsyn": "Modified AF-ECGSYN",
    "cvae": "Plain conditional CVAE-Lite",
    "wgan_gp": "Conditional WGAN-GP-Lite",
    "pulse2pulse": "Pulse2Pulse-Lite",
    "sssd_ecg": "SSSD-ECG-Lite",
}


def verify_vendor(name: str) -> dict:
    manifest_path = ROOT / "vendor" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Missing pinned upstream source. Re-extract the complete server Lite patch.")
    item = json.loads(manifest_path.read_text(encoding="utf-8"))[name]
    for filename, digest in item["files"].items():
        path = ROOT / "vendor" / name / filename
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Upstream source hash mismatch: {path}")
    return item


def timestep_embedding(steps: torch.Tensor, dimension: int) -> torch.Tensor:
    """The upstream sinusoidal embedding, with device derived from its input."""
    half = dimension // 2
    if half < 2 or dimension % 2:
        raise ValueError("Diffusion embedding dimension must be even and >= 4")
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=steps.device) / (half - 1)
    )
    phases = steps.reshape(-1, 1).float() * frequencies[None]
    return torch.cat((torch.sin(phases), torch.cos(phases)), dim=1)


def _load_sssd_sources() -> types.ModuleType:
    verify_vendor("sssd_ecg")
    directory = ROOT / "vendor" / "sssd_ecg"
    # Remove the single-process logging decorator and unused training-helper
    # imports. No S4 equations, connections, kernels or parameters are replaced.
    path = directory / "S4Model.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), str(path))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module in ("pytorch_lightning.utilities", "tqdm")
        or isinstance(node, ast.Import) and all(alias.name == "yaml" for alias in node.names)
    )]
    s4 = types.ModuleType("beatcal_server_upstream_s4")
    s4.__file__ = str(path)
    s4.rank_zero_only = lambda function: function
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), s4.__dict__)
    # Deliberately use the official pure-PyTorch Cauchy fallback without a build step,
    # regardless of unrelated optional packages installed in the user's env.
    s4.has_cauchy_extension = False
    s4.has_pykeops = False
    s4.cauchy_slow = lambda v, z, w: (v.unsqueeze(-1) / (z.unsqueeze(-2) - w.unsqueeze(-1))).sum(-2)
    path = directory / "SSSD_ECG.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), str(path))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module in ("utils.util", "models.S4Model")
    )]
    model = types.ModuleType("beatcal_server_upstream_sssd")
    model.__file__ = str(path)
    model.calc_diffusion_step_embedding = timestep_embedding
    model.S4Layer = s4.S4Layer
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), model.__dict__)
    return model


class CheckpointBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, inputs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.block, inputs, use_reentrant=False)
        return self.block(inputs)


class SSSDLite(nn.Module):
    def __init__(self, settings: dict, length: int = 2500):
        super().__init__()
        module = _load_sssd_sources()
        self.network = module.SSSD_ECG(
            in_channels=1, out_channels=1,
            res_channels=settings["sssd_channels"], skip_channels=settings["sssd_channels"],
            num_res_layers=settings["sssd_layers"],
            diffusion_step_embed_dim_in=32, diffusion_step_embed_dim_mid=64,
            diffusion_step_embed_dim_out=64, s4_lmax=length,
            s4_d_state=settings["sssd_state"], s4_dropout=0.0,
            s4_bidirectional=1, s4_layernorm=1, label_embed_classes=0,
        )
        # Upstream uses expanded (stride-zero) S4 buffers. New torch versions
        # cannot copy a state_dict into overlapping storage; materialize the
        # same values before training/loading without changing the SSM itself.
        for child in self.network.modules():
            for key, value in child._buffers.items():
                if value is not None and not value.is_contiguous():
                    child._buffers[key] = value.contiguous()
        if settings.get("activation_checkpointing", True):
            self.network.residual_layer.residual_blocks = nn.ModuleList([
                CheckpointBlock(block) for block in self.network.residual_layer.residual_blocks
            ])

    def forward(self, signal: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        return self.network((signal, None, steps.reshape(-1, 1)))


def build_pulse(settings: dict, length: int = 2500) -> tuple[nn.Module, nn.Module]:
    verify_vendor("pulse2pulse")
    path = ROOT / "vendor" / "pulse2pulse" / "pulse2pulse.py"
    spec = importlib.util.spec_from_file_location("beatcal_server_upstream_pulse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    size = settings["pulse_model_size"]
    generator = module.WaveGANGenerator(model_size=size, ngpus=1, num_channels=1, upsample=True)
    critic = module.WaveGANDiscriminator(model_size=size, ngpus=1, num_channels=1)
    # The original fully-connected head is hard-coded for 12-lead lengths.
    # Infer its input for the same 2500-point, single-lead adaptation as before.
    critic.fc1 = nn.Identity()
    with torch.no_grad():
        width = critic(torch.zeros(2, 1, length)).shape[1]
        actual = generator(torch.zeros(1, 1, length))
    if actual.shape != (1, 1, length):
        raise RuntimeError(f"Upstream Pulse2Pulse returned {actual.shape}")
    critic.fc1 = nn.Linear(width, 1)
    nn.init.kaiming_normal_(critic.fc1.weight)
    nn.init.zeros_(critic.fc1.bias)
    return generator, critic


class UpsampleBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 7, padding=3)
        self.norm = nn.GroupNorm(1, outputs)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(F.interpolate(value, scale_factor=2, mode="linear", align_corners=False))))


class ConditionalGenerator(nn.Module):
    def __init__(self, width: int, latent_dim: int, length: int = 2500):
        super().__init__()
        self.latent_dim, self.length = latent_dim, length
        self.base_length, self.width = math.ceil(length / 16), width
        self.project = nn.Linear(latent_dim + 5, width * self.base_length)
        channels = [width, max(8, width // 2), max(8, width // 4), 8, 8]
        self.network = nn.Sequential(*[
            UpsampleBlock(a, b) for a, b in zip(channels[:-1], channels[1:])
        ], nn.Conv1d(8, 1, 7, padding=3), nn.Tanh())

    def forward(self, latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        hidden = self.project(torch.cat((latent, condition), dim=1))
        return self.network(hidden.view(-1, self.width, self.base_length))[..., :self.length]


class ConditionalCritic(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        channels = [6, width, width * 2, width * 4, width * 8]
        layers = []
        for a, b in zip(channels[:-1], channels[1:]):
            layers.extend((nn.Conv1d(a, b, 15, stride=4, padding=7), nn.LeakyReLU(0.2)))
        self.network = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1))
        self.output = nn.Linear(channels[-1], 1)

    def forward(self, signal: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        condition_map = condition[:, :, None].expand(-1, -1, signal.shape[-1])
        return self.output(self.network(torch.cat((signal, condition_map), dim=1)).squeeze(-1)).reshape(-1)


class ConditionalVAELite(nn.Module):
    def __init__(self, width: int, latent_dim: int, length: int = 2500):
        super().__init__()
        self.latent_dim = latent_dim
        channels = [1, 8, 16, 32, width]
        blocks = []
        for a, b in zip(channels[:-1], channels[1:]):
            blocks.extend((nn.Conv1d(a, b, 7, stride=2, padding=3), nn.GroupNorm(1, b), nn.SiLU()))
        self.encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.context = nn.Sequential(nn.Linear(width * 8 + 5, 64), nn.SiLU())
        self.mean = nn.Linear(64, latent_dim)
        self.logvar = nn.Linear(64, latent_dim)
        self.decoder = ConditionalGenerator(width, latent_dim, length)

    def forward(self, signal: torch.Tensor, condition: torch.Tensor):
        hidden = self.context(torch.cat((self.encoder(signal), condition), dim=1))
        mean, logvar = self.mean(hidden), self.logvar(hidden).clamp(-12, 8)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.decoder(latent, condition), mean, logvar


def build_models(name: str, settings: dict, length: int = 2500) -> dict[str, nn.Module]:
    if name == "cvae":
        return {"model": ConditionalVAELite(settings["width"], settings["latent_dim"], length)}
    if name == "wgan_gp":
        return {"generator": ConditionalGenerator(settings["width"], settings["latent_dim"], length),
                "critic": ConditionalCritic(settings["critic_width"])}
    if name == "pulse2pulse":
        generator, critic = build_pulse(settings, length)
        return {"generator": generator, "critic": critic}
    if name == "sssd_ecg":
        return {"model": SSSDLite(settings, length)}
    if name == "ecgsyn":
        return {}
    raise ValueError(name)


def parameter_counts(models: dict[str, nn.Module]) -> dict[str, int]:
    return {key: sum(p.numel() for p in model.parameters()) for key, model in models.items()}
