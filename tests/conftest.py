import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "AI_sample_CAD"


@pytest.fixture(scope="session")
def data_dir():
    if not DATA.exists():
        pytest.skip("the supplied AI_sample_CAD folder is not here")
    return DATA
