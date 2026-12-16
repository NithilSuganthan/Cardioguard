"""Project paths. All scripts read data from ./data and write to ./results."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = RES / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
