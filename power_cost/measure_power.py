"""Run the network-forward energy estimator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nisp_final.energy import main


if __name__ == "__main__":
    main()
