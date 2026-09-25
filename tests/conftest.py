"""Make the analysis scripts importable the same way they import each other
(script directory on sys.path)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "identification"))
sys.path.insert(0, str(ROOT / "src" / "proteoquant"))
sys.path.insert(0, str(ROOT / "src" / "contamspot"))
