from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check CUDA and one CVAE-PINN backward pass")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu")
    args = parser.parse_args()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Python:       {sys.version.split()[0]}")
    print(f"Platform:     {platform.platform()}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"CUDA usable:  {torch.cuda.is_available()}")
    print(f"Selected:     {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        properties = torch.cuda.get_device_properties(device)
        print(f"GPU:          {torch.cuda.get_device_name(device)}")
        print(f"VRAM:         {properties.total_memory / 1024**3:.1f} GiB")

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from af_pinn_gen.losses import LossComputer
    from af_pinn_gen.models import ConditionalVAEPINN

    model_config = {
        "z_morph": 8,
        "z_rhythm": 4,
        "condition_dim": 5,
        "hidden_dim": 32,
        "depth": 2,
        "fourier_features": 4,
        "num_fwave": 3,
        "output_mode": "structured",
    }
    loss_config = {
        "waveform_l1": 1.0,
        "mrstft": 0.1,
        "kl": 0.001,
        "phase_ode": 0.1,
        "fwave_ode": 0.05,
        "rhythm_condition": 0.1,
        "fwave_condition": 0.05,
        "fwave_supervision": 0.1,
        "baseline_smooth": 0.01,
        "physics_start_epoch": 0,
        "physics_warmup_epochs": 1,
        "kl_warmup_epochs": 1,
        "stft_fft_sizes": [32, 64],
    }
    model = ConditionalVAEPINN(model_config).to(device)
    losses = LossComputer(loss_config).to(device)
    batch_size, length = 2, 512
    time = (
        torch.arange(length, dtype=torch.float32, device=device)
        .view(1, length, 1)
        .expand(batch_size, -1, -1)
        / 250.0
    ).contiguous().requires_grad_(True)
    batch = {
        "signal": torch.randn(batch_size, 1, length, device=device) * 0.1,
        "fwave": torch.randn(batch_size, 1, length, device=device) * 0.01,
        "condition": torch.rand(batch_size, 5, device=device),
        "time": time,
    }
    output = model(batch["signal"], batch["time"], batch["condition"])
    total, metrics = losses(output, batch, model.generator, epoch=0, compute_physics=True)
    total.backward()
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite loss in runtime check")
    if not any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("No parameter gradients were produced")
    print(f"Loss:         {float(total.detach().cpu()):.6f}")
    print(f"Phase ODE:    {float(metrics['phase_ode'].cpu()):.6f}")
    print(f"f-wave ODE:   {float(metrics['fwave_ode'].cpu()):.6f}")
    if device.type == "cuda":
        print(f"Peak VRAM:    {torch.cuda.max_memory_allocated(device) / 1024**3:.3f} GiB")
    print("Training runtime check: PASS")


if __name__ == "__main__":
    main()
