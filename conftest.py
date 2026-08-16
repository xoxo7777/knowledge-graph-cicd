"""
Pytest configuration — ensures src.* imports work regardless of where pytest is invoked.
"""
import sys
import os

# Add the project root to sys.path so 'src' package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
