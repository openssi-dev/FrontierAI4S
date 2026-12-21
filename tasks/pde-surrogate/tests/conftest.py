"""Import task tools from the checkout without installing them as a package."""
from pathlib import Path
import sys

ENVIRONMENT = Path(__file__).resolve().parents[1] / "environment"
sys.path.insert(0, str(ENVIRONMENT / "evaluation"))
