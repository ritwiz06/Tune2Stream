from pathlib import Path

from tune2stream.config import load_config


def test_load_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
        data:
          raw_dir: custom/raw
        training:
          seed: 17
        """
    )
    cfg = load_config(cfg_path)
    assert cfg.data.raw_dir == Path("custom/raw")
    assert cfg.training.seed == 17
