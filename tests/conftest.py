"""
conftest.py — pytest configuration for the Neural Myth Buster test suite.

Ensures that `src.backend` is importable when running pytest from the project root.
"""

import sys
import os

# Add the project root to sys.path so 'from src.backend.nn_core import ...' works
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
