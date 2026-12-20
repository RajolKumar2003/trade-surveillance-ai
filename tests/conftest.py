import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surveillance import config  # noqa: E402
from surveillance.simulator import SimConfig, generate  # noqa: E402


@pytest.fixture(scope="session")
def small_world():
    cfg = SimConfig(n_normal=150, n_heavy=10, n_travellers=8, n_families=2, n_lucky=2, n_quitters=6,
                    n_pw_resetters=5, n_ato=5, n_multi_rings=2, n_collusion_pairs=2, n_latency=4,
                    n_laundering=4, seed=3)
    return generate(cfg)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setattr(config, "LLM_API_KEY", "")
