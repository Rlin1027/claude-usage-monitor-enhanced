# Claude Usage Monitor Enhanced

Enhanced toolkit for analyzing, optimizing, and benchmarking [Claude Code Usage Monitor](https://github.com/Maciek-roboblog/Claude-Code-Usage-Monitor) usage patterns and costs.

Built on top of the popular Claude Code Usage Monitor (6.5k stars), this package adds three powerful modules for deep usage analysis, cost optimization, and performance benchmarking — without modifying any original source code.

## Modules

### Analysis (`analysis.py`)

Deep usage pattern analysis, cost breakdowns, model mix evaluation, and anomaly detection.

- **UsagePatternAnalyzer** — Detect usage patterns from sessions: peak hours, burst detection, session efficiency (output/input ratio, cache hit rate), daily distribution
- **CostBreakdownAnalyzer** — Detailed cost analysis by model and token type, cost-per-task metrics, cache savings quantification, monthly cost projections
- **ModelMixAnalyzer** — Model usage distribution, cost-effectiveness scoring per model, optimal model mix recommendations for budget, side-by-side cost comparison
- **TokenEfficiencyAnalyzer** — Input/output/cache token ratios, wasteful pattern detection, cache effectiveness scoring, optimization potential estimation
- **AnomalyDetector** — Cost and token anomaly detection (statistical), usage pattern change detection, actionable alert generation

```python
from claude_usage_monitor_enhanced import CostBreakdownAnalyzer, AnomalyDetector

analyzer = CostBreakdownAnalyzer()
entries = [
    {"model": "claude-3-5-sonnet", "input_tokens": 5000, "output_tokens": 2000, "cost_usd": 0.045},
    {"model": "claude-3-opus", "input_tokens": 3000, "output_tokens": 1000, "cost_usd": 0.12},
]
breakdown = analyzer.analyze_costs(entries)
print(f"Total cost: ${breakdown['total_cost']:.4f}")
print(f"Model breakdown: {breakdown['by_model']}")

detector = AnomalyDetector()
alerts = detector.generate_alerts(entries)
for alert in alerts:
    print(f"[{alert['severity']}] {alert['message']}")
```

### Optimization (`optimization.py`)

Smart recommendations for plan selection, cost reduction, usage scheduling, and budget planning.

- **PlanOptimizer** — Recommend optimal subscription plan (Pro/Max5/Max20), side-by-side plan comparison, utilization analysis, plan mismatch detection
- **CostOptimizer** — Model selection for cost savings, savings potential calculation, cache strategy recommendations, budget allocation across task types
- **UsageScheduler** — Distribute tasks across 5-hour blocks, estimate remaining block capacity, cost-efficient task ordering, limit risk detection
- **ModelRouter** — Task-complexity-budget-aware model routing, routing rule generation from history, task cost estimation, strategy comparison
- **BudgetPlanner** — Weekly budget allocation, spending forecasts, mid-period adjustment recommendations, ROI analysis

```python
from claude_usage_monitor_enhanced import PlanOptimizer, BudgetPlanner

optimizer = PlanOptimizer()
usage = {"total_tokens": 50000, "total_cost": 25.0, "total_messages": 500}
rec = optimizer.recommend_plan(usage)
print(f"Recommended: {rec['recommended_plan']} (saves ${rec.get('potential_savings', 0):.2f}/mo)")

planner = BudgetPlanner()
forecast = planner.forecast_spending(
    current_entries=[{"cost_usd": 0.5}, {"cost_usd": 0.3}],
    days_remaining=20,
)
print(f"Projected monthly: ${forecast['projected_total']:.2f}")
```

### Benchmark (`benchmark.py`)

Performance benchmarking for burn rates, plan utilization, cost effectiveness, and forecasting.

- **BurnRateBenchmark** — Calculate and compare burn rates (tokens/min, cost/hour), estimate time to limit, trend analysis (increasing/stable/decreasing)
- **PlanUtilizationBenchmark** — Score utilization 0-100 for tokens/cost/messages, efficiency tracking over time, underutilization detection, ideal usage comparison
- **CostPerformanceBenchmark** — Effective cost-per-token by model, model value scoring, period-over-period efficiency comparison, cache ROI calculation
- **ForecastBenchmark** — Daily and monthly usage forecasting, forecast accuracy scoring, best/average/worst case scenario generation
- **BenchmarkReporter** — Orchestrate all benchmarks, generate human-readable reports, period comparisons, actionable recommendations

```python
from claude_usage_monitor_enhanced import BenchmarkReporter

reporter = BenchmarkReporter()
entries = [
    {"model": "claude-3-5-sonnet", "input_tokens": 5000, "output_tokens": 2000,
     "cache_creation_tokens": 500, "cache_read_tokens": 300, "cost_usd": 0.045},
]
result = reporter.run_full_benchmark(entries, plan="pro")
print(reporter.generate_report(result))

recs = reporter.generate_recommendations(result)
for r in recs:
    print(f"[{r['category']}] {r['recommendation']}")
```

## Installation

```bash
git clone https://github.com/Rlin1027/claude-usage-monitor-enhanced.git
cd claude-usage-monitor-enhanced
```

## Testing

```bash
python3 -m pytest tests/test_analysis.py tests/test_optimization.py tests/test_benchmark.py -v
```

128 tests covering all 15 classes across 3 modules.

## Project Structure

```
claude-usage-monitor-enhanced/
├── src/claude_monitor/                # Original monitor (untouched)
│   ├── core/                          # Models, pricing, plans, calculations
│   ├── data/                          # Aggregation, analysis, reader
│   ├── cli/                           # CLI interface
│   └── utils/                         # Time utils, formatters
├── claude_usage_monitor_enhanced/     # Enhanced modules
│   ├── __init__.py                    # Package exports (15 classes)
│   ├── analysis.py                    # Usage pattern analysis
│   ├── optimization.py                # Cost optimization
│   └── benchmark.py                   # Performance benchmarking
└── tests/
    ├── test_analysis.py               # 47 tests
    ├── test_optimization.py           # 41 tests
    └── test_benchmark.py              # 40 tests
```

## License

MIT — Same as the original Claude Code Usage Monitor.
