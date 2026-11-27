"""Explanation agreement, stability and exploratory predictive statistics."""
from .agreement import compare_rankings, importance_frame, ranking_comparisons
from .stability import selection_stability, magnitude_stability
from .ale_comparison import compare_curves, ale_comparisons
from .statistics import holm_adjust, predictive_tests
from .runner import run_analysis
