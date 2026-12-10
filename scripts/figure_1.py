from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parents[1]
(root / "generated").mkdir(exist_ok=True)
copyfile(root / "artwork/framework.pdf", root / "generated/figure_1.pdf")
