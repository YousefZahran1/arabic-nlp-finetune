from pathlib import Path

import yaml

from src.train.finetune import load_config


def test_config_loads(tmp_path: Path):
    cfg_data = {
        "base_model": "test-model",
        "num_labels": 3,
        "training": {
            "output_dir": "checkpoints/test",
            "num_train_epochs": 1,
            "learning_rate": 0.0001,
            "per_device_train_batch_size": 8,
        },
    }
    p = tmp_path / "test.yml"
    p.write_text(yaml.safe_dump(cfg_data))
    cfg = load_config(p)
    assert cfg.base_model == "test-model"
    assert cfg.num_labels == 3
    assert cfg.epochs == 1
