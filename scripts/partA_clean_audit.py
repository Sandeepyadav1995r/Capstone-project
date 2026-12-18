
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import clean_all  # noqa: E402
from src.validate_data import validate_all  # noqa: E402


def main() -> None:
    clean_all(data_dir=ROOT / "data", out_dir=ROOT / "data" / "cleaned")
    validate_all(cleaned_dir=ROOT / "data" / "cleaned")


if __name__ == "__main__":
    main()
