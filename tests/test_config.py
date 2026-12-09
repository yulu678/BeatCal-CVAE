from af_pinn_gen.config import apply_overrides


def test_dotted_overrides():
    config = {"seed": 1, "loss": {"phase_ode": 0.1}}
    result = apply_overrides(config, ["seed=42", "loss.phase_ode=0"])
    assert result["seed"] == 42
    assert result["loss"]["phase_ode"] == 0
