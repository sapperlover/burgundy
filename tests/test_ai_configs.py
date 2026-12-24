from pathlib import Path
import json

import pytest

from burgundy.ai import evaluate, experiment, train
from burgundy.ai.train import TrainConfig


PRESET_DIR = Path(__file__).resolve().parents[1] / "configs" / "presets"
EXPECTED_PRESETS = {
    "local_smoke.json",
    "mcts_128x2_local.json",
    "mcts_128x2_cloud_4090d.json",
    "mcts_256x4_offline_scale.json",
    "eval_dev.json",
    "eval_final.json",
}


def test_presets_directory_contains_expected_files():
    assert {path.name for path in PRESET_DIR.glob("*.json")} == EXPECTED_PRESETS


@pytest.mark.parametrize(
    "path",
    sorted(PRESET_DIR.glob("*.json")),
    ids=lambda path: path.stem,
)
def test_preset_loads_and_validates(path, monkeypatch, tmp_path, capsys):
    document = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    assert isinstance(document.get("meta"), dict)

    if path.stem.startswith("eval_"):
        captured = []

        def fake_evaluate_specs(challenger, opponent, **kwargs):
            captured.append((challenger, opponent, kwargs))
            return {"ok": True}

        monkeypatch.setattr(evaluate, "evaluate_specs", fake_evaluate_specs)
        checkpoint = tmp_path / "model.pt"
        checkpoint.write_bytes(b"checkpoint")
        evaluate.main([
            "--config", str(path),
            "--challenger", str(checkpoint),
            "--opponent", str(checkpoint),
        ])
        capsys.readouterr()

        challenger, opponent, kwargs = captured[0]
        evaluate._validate_configuration(
            challenger,
            opponent,
            kwargs["pairs"],
            kwargs["board"],
            kwargs["simulations"],
            kwargs["opponent_simulations"],
            cpuct=kwargs["cpuct"],
            fpu_reduction=kwargs["fpu_reduction"],
            max_round_crossings=kwargs["max_round_crossings"],
            cpw_k=kwargs["cpw_k"],
            cpw_alpha=kwargs["cpw_alpha"],
            search_backend=kwargs["search_backend"],
        )
        assert kwargs["search_backend"] == "native"
    else:
        captured = []

        def fake_run_experiment(output, resume, overrides, iterations, device, offline_from):
            captured.append(overrides)

        monkeypatch.setattr(experiment, "run_experiment", fake_run_experiment)
        train.main([
            "--output", str(tmp_path / "output.pt"),
            "--config", str(path),
        ])

        overrides = captured[0]
        assert "meta" not in overrides
        config = TrainConfig(**overrides)
        experiment._validate_config(config)
        assert config.algorithm == "mcts"
        assert config.search_backend == "native"
