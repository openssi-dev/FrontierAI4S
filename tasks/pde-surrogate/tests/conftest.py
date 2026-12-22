"""Load the task's evaluation modules in repository tests."""
from pathlib import Path
import sys

TESTS = Path(__file__).resolve().parent
ENV = TESTS.parent / "environment"
sys.path[:0] = map(str, (TESTS, ENV / "evaluation", ENV / "data" / "experimental", ENV / "data" / "release"))
