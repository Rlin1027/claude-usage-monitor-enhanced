"""Claude Usage Monitor Enhanced - Analysis, Optimization & Benchmarking Tools.

Enhanced toolkit for analyzing, optimizing, and benchmarking
Claude Code usage patterns and costs.
"""

from .analysis import (
    AnomalyDetector,
    CostBreakdownAnalyzer,
    ModelMixAnalyzer,
    TokenEfficiencyAnalyzer,
    UsagePatternAnalyzer,
)
from .benchmark import (
    BenchmarkReporter,
    BurnRateBenchmark,
    CostPerformanceBenchmark,
    ForecastBenchmark,
    PlanUtilizationBenchmark,
)
from .optimization import (
    BudgetPlanner,
    CostOptimizer,
    ModelRouter,
    PlanOptimizer,
    UsageScheduler,
)

__version__ = "1.0.0"

__all__ = [
    # Analysis
    "UsagePatternAnalyzer",
    "CostBreakdownAnalyzer",
    "ModelMixAnalyzer",
    "TokenEfficiencyAnalyzer",
    "AnomalyDetector",
    # Optimization
    "PlanOptimizer",
    "CostOptimizer",
    "UsageScheduler",
    "ModelRouter",
    "BudgetPlanner",
    # Benchmark
    "BurnRateBenchmark",
    "PlanUtilizationBenchmark",
    "CostPerformanceBenchmark",
    "ForecastBenchmark",
    "BenchmarkReporter",
]
