"""Make the pipeline modules (src/) and the service package (serving/) importable from the tests. All test data is made up."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
