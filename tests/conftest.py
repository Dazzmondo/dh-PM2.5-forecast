"""Make the pipeline modules in src/ importable from the tests. All test data is made up."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
