from __future__ import annotations

import os
import tempfile
from pathlib import Path

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)
if not os.environ.get("MPLCONFIGDIR"):
    matplotlib_cache = Path(tempfile.gettempdir()) / "pff-matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_cache)

from models.lgbm_model import LGBMForecaster
from models.prophet_model import ProphetForecaster
from models.tft_model import TFTForecaster


def model_registry() -> dict[str, object]:
    return {
        "prophet": ProphetForecaster(),
        "lgbm": LGBMForecaster(),
        "tft": TFTForecaster(),
    }
