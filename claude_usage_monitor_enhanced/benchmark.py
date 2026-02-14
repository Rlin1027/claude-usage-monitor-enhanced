"""
Benchmark module for Claude Usage Monitor Enhanced.

Provides comprehensive benchmarking, forecasting, and cost-performance analysis
for Claude API usage patterns.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple
from statistics import mean, median, stdev


# Pricing constants (per MTok)
PRICING = {
    "claude-opus-4-6": {"input": 15.0, "output": 75.0},
    "claude-sonnet-4-5": {"input": 3.0, "output": 15.0},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
    "claude-haiku-4": {"input": 0.25, "output": 1.25},
}

# Plan limits
PLANS = {
    "pro": {"tokens": 19_000_000, "cost": 18.0, "messages": 250},
    "max5": {"tokens": 88_000_000, "cost": 35.0, "messages": 1000},
    "max20": {"tokens": 220_000_000, "cost": 140.0, "messages": 2000},
}


class BurnRateBenchmark:
    """Benchmark and compare token/cost burn rates."""

    @staticmethod
    def calculate_burn_rate(tokens: int, duration_minutes: float) -> Dict[str, float]:
        """
        Calculate burn rate metrics.

        Args:
            tokens: Total tokens consumed
            duration_minutes: Duration in minutes

        Returns:
            dict with tokens_per_min and cost_per_hour (estimated)
        """
        if duration_minutes <= 0:
            return {"tokens_per_min": 0.0, "cost_per_hour": 0.0}

        tokens_per_min = tokens / duration_minutes
        # Estimate cost assuming average pricing ($3/MTok)
        cost_per_hour = (tokens_per_min * 60 / 1_000_000) * 3.0

        return {
            "tokens_per_min": round(tokens_per_min, 2),
            "cost_per_hour": round(cost_per_hour, 4)
        }

    @staticmethod
    def compare_burn_rates(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Rank sessions by consumption speed.

        Args:
            sessions: list of session dicts with total_tokens, duration_minutes

        Returns:
            dict with ranked sessions and stats
        """
        if not sessions:
            return {"ranked": [], "avg_tokens_per_min": 0.0}

        rates = []
        for session in sessions:
            tokens = session.get("total_tokens", 0)
            duration = session.get("duration_minutes", 0)
            if duration > 0:
                tpm = tokens / duration
                rates.append({
                    "session": session,
                    "tokens_per_min": round(tpm, 2),
                })

        ranked = sorted(rates, key=lambda x: x["tokens_per_min"], reverse=True)
        avg_tpm = mean([r["tokens_per_min"] for r in ranked]) if ranked else 0.0

        return {
            "ranked": ranked,
            "avg_tokens_per_min": round(avg_tpm, 2)
        }

    @staticmethod
    def estimate_time_to_limit(
        burn_rate: Dict[str, float], plan: str, current_usage: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Estimate time until hitting plan limits.

        Args:
            burn_rate: dict with tokens_per_min, cost_per_hour
            plan: plan name (pro/max5/max20)
            current_usage: dict with tokens_used, cost_used, messages_used

        Returns:
            dict with time estimates for each limit type
        """
        plan_limits = PLANS.get(plan.lower(), PLANS["pro"])

        tokens_remaining = plan_limits["tokens"] - current_usage.get("tokens_used", 0)
        cost_remaining = plan_limits["cost"] - current_usage.get("cost_used", 0)
        messages_remaining = plan_limits["messages"] - current_usage.get("messages_used", 0)

        tokens_per_min = burn_rate.get("tokens_per_min", 0)
        cost_per_hour = burn_rate.get("cost_per_hour", 0)

        # Estimate messages per hour (assume ~200 tokens per message)
        msgs_per_hour = (tokens_per_min * 60) / 200 if tokens_per_min > 0 else 0

        results = {}

        if tokens_per_min > 0:
            results["tokens_limit_minutes"] = round(tokens_remaining / tokens_per_min, 2)
        else:
            results["tokens_limit_minutes"] = float("inf")

        if cost_per_hour > 0:
            results["cost_limit_hours"] = round(cost_remaining / cost_per_hour, 2)
        else:
            results["cost_limit_hours"] = float("inf")

        if msgs_per_hour > 0:
            results["messages_limit_hours"] = round(messages_remaining / msgs_per_hour, 2)
        else:
            results["messages_limit_hours"] = float("inf")

        return results

    @staticmethod
    def analyze_burn_rate_trend(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze if burn rate is increasing, stable, or decreasing.

        Args:
            sessions: chronologically ordered session list

        Returns:
            dict with trend analysis
        """
        if len(sessions) < 2:
            return {"trend": "insufficient_data", "direction": None}

        rates = []
        for session in sessions:
            tokens = session.get("total_tokens", 0)
            duration = session.get("duration_minutes", 0)
            if duration > 0:
                rates.append(tokens / duration)

        if len(rates) < 2:
            return {"trend": "insufficient_data", "direction": None}

        # Simple linear trend: compare first half vs second half
        mid = len(rates) // 2
        first_half_avg = mean(rates[:mid])
        second_half_avg = mean(rates[mid:])

        diff_pct = ((second_half_avg - first_half_avg) / first_half_avg * 100) if first_half_avg > 0 else 0

        if abs(diff_pct) < 5:
            trend = "stable"
        elif diff_pct > 0:
            trend = "increasing"
        else:
            trend = "decreasing"

        return {
            "trend": trend,
            "direction": diff_pct,
            "first_half_avg_tpm": round(first_half_avg, 2),
            "second_half_avg_tpm": round(second_half_avg, 2)
        }


class PlanUtilizationBenchmark:
    """Score plan utilization efficiency."""

    @staticmethod
    def score_utilization(plan: str, usage: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate utilization score (0-100) for tokens/cost/messages.

        Args:
            plan: plan name
            usage: dict with tokens_used, cost_used, messages_used

        Returns:
            dict with utilization scores
        """
        plan_limits = PLANS.get(plan.lower(), PLANS["pro"])

        token_util = (usage.get("tokens_used", 0) / plan_limits["tokens"]) * 100
        cost_util = (usage.get("cost_used", 0) / plan_limits["cost"]) * 100
        msg_util = (usage.get("messages_used", 0) / plan_limits["messages"]) * 100

        return {
            "token_utilization": round(min(token_util, 100), 2),
            "cost_utilization": round(min(cost_util, 100), 2),
            "message_utilization": round(min(msg_util, 100), 2),
            "overall": round(mean([token_util, cost_util, msg_util]), 2)
        }

    @staticmethod
    def compare_plan_efficiency(plan: str, usage_history: List[Dict[str, float]]) -> Dict[str, Any]:
        """
        Compare efficiency over time.

        Args:
            plan: plan name
            usage_history: chronological list of usage snapshots

        Returns:
            dict with efficiency trend
        """
        if not usage_history:
            return {"trend": "no_data"}

        scores = []
        for usage in usage_history:
            score = PlanUtilizationBenchmark.score_utilization(plan, usage)
            scores.append(score["overall"])

        return {
            "efficiency_scores": scores,
            "avg_efficiency": round(mean(scores), 2),
            "trend": "improving" if len(scores) > 1 and scores[-1] > scores[0] else "stable"
        }

    @staticmethod
    def detect_underutilization(plan: str, usage: Dict[str, float]) -> Dict[str, Any]:
        """
        Detect wasted capacity.

        Args:
            plan: plan name
            usage: current usage dict

        Returns:
            dict with underutilization analysis
        """
        scores = PlanUtilizationBenchmark.score_utilization(plan, usage)
        plan_limits = PLANS.get(plan.lower(), PLANS["pro"])

        underutilized = scores["overall"] < 50

        wasted = {
            "tokens": plan_limits["tokens"] - usage.get("tokens_used", 0),
            "cost": round(plan_limits["cost"] - usage.get("cost_used", 0), 2),
            "messages": plan_limits["messages"] - usage.get("messages_used", 0)
        }

        return {
            "underutilized": underutilized,
            "utilization_score": scores["overall"],
            "wasted_capacity": wasted
        }

    @staticmethod
    def benchmark_against_ideal(plan: str, usage: Dict[str, float]) -> Dict[str, Any]:
        """
        Compare to ideal usage pattern (target 85% utilization).

        Args:
            plan: plan name
            usage: current usage

        Returns:
            dict with ideal vs actual comparison
        """
        scores = PlanUtilizationBenchmark.score_utilization(plan, usage)
        ideal = 85.0

        gap = ideal - scores["overall"]

        return {
            "ideal_utilization": ideal,
            "actual_utilization": scores["overall"],
            "gap": round(gap, 2),
            "status": "optimal" if abs(gap) < 10 else "suboptimal"
        }


class CostPerformanceBenchmark:
    """Cost-effectiveness metrics."""

    @staticmethod
    def calculate_cost_per_token(entries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate effective cost per token by model.

        Args:
            entries: list of usage entries

        Returns:
            dict mapping model to cost per million tokens
        """
        model_stats = {}

        for entry in entries:
            model = entry.get("model", "unknown")
            tokens = entry.get("input_tokens", 0) + entry.get("output_tokens", 0)
            cost = entry.get("cost_usd", 0)

            if model not in model_stats:
                model_stats[model] = {"total_tokens": 0, "total_cost": 0.0}

            model_stats[model]["total_tokens"] += tokens
            model_stats[model]["total_cost"] += cost

        results = {}
        for model, stats in model_stats.items():
            if stats["total_tokens"] > 0:
                cost_per_mtok = (stats["total_cost"] / stats["total_tokens"]) * 1_000_000
                results[model] = round(cost_per_mtok, 2)

        return results

    @staticmethod
    def benchmark_model_value(entries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate value score per model (output quality proxy vs cost).

        Value = output_tokens / cost_usd (higher = better value)

        Args:
            entries: list of usage entries

        Returns:
            dict mapping model to value score
        """
        model_stats = {}

        for entry in entries:
            model = entry.get("model", "unknown")
            output = entry.get("output_tokens", 0)
            cost = entry.get("cost_usd", 0)

            if model not in model_stats:
                model_stats[model] = {"total_output": 0, "total_cost": 0.0}

            model_stats[model]["total_output"] += output
            model_stats[model]["total_cost"] += cost

        results = {}
        for model, stats in model_stats.items():
            if stats["total_cost"] > 0:
                value = stats["total_output"] / stats["total_cost"]
                results[model] = round(value, 2)

        return results

    @staticmethod
    def compare_cost_efficiency(
        period1: List[Dict[str, Any]], period2: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compare efficiency between two periods.

        Args:
            period1: first period entries
            period2: second period entries

        Returns:
            dict with efficiency comparison
        """
        p1_total_tokens = sum(e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in period1)
        p1_total_cost = sum(e.get("cost_usd", 0) for e in period1)

        p2_total_tokens = sum(e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in period2)
        p2_total_cost = sum(e.get("cost_usd", 0) for e in period2)

        p1_eff = (p1_total_tokens / p1_total_cost) if p1_total_cost > 0 else 0
        p2_eff = (p2_total_tokens / p2_total_cost) if p2_total_cost > 0 else 0

        improvement = ((p2_eff - p1_eff) / p1_eff * 100) if p1_eff > 0 else 0

        return {
            "period1_efficiency": round(p1_eff, 2),
            "period2_efficiency": round(p2_eff, 2),
            "improvement_pct": round(improvement, 2)
        }

    @staticmethod
    def calculate_cache_roi(entries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate return on caching investment.

        Cache savings = (cache_read_tokens * input_price * 0.9) - (cache_creation_tokens * input_price * 0.25)

        Args:
            entries: usage entries with cache data

        Returns:
            dict with cache ROI metrics
        """
        total_cache_creation = sum(e.get("cache_creation_tokens", 0) for e in entries)
        total_cache_read = sum(e.get("cache_read_tokens", 0) for e in entries)

        # Estimate average input price at $3/MTok
        avg_input_price = 3.0

        cache_creation_cost = (total_cache_creation / 1_000_000) * avg_input_price * 1.25
        cache_read_cost = (total_cache_read / 1_000_000) * avg_input_price * 0.1

        # Hypothetical cost without caching
        no_cache_cost = (total_cache_read / 1_000_000) * avg_input_price

        savings = no_cache_cost - (cache_creation_cost + cache_read_cost)
        roi = (savings / cache_creation_cost * 100) if cache_creation_cost > 0 else 0

        return {
            "cache_creation_cost": round(cache_creation_cost, 4),
            "cache_read_cost": round(cache_read_cost, 4),
            "savings": round(savings, 4),
            "roi_pct": round(roi, 2)
        }


class ForecastBenchmark:
    """Forecast accuracy and projections."""

    @staticmethod
    def forecast_daily_usage(history: List[Dict[str, Any]], days_ahead: int) -> Dict[str, Any]:
        """
        Project daily usage based on historical pattern.

        Args:
            history: list of daily usage dicts with tokens, cost, timestamp
            days_ahead: number of days to forecast

        Returns:
            dict with daily projections
        """
        if not history:
            return {"forecast": []}

        daily_tokens = [h.get("total_tokens", 0) for h in history]
        daily_costs = [h.get("cost_usd", 0) for h in history]

        avg_tokens = mean(daily_tokens)
        avg_cost = mean(daily_costs)

        forecast = []
        for i in range(1, days_ahead + 1):
            forecast.append({
                "day": i,
                "projected_tokens": round(avg_tokens, 2),
                "projected_cost": round(avg_cost, 4)
            })

        return {"forecast": forecast, "avg_daily_tokens": round(avg_tokens, 2)}

    @staticmethod
    def forecast_monthly_cost(history: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Project monthly cost from historical data.

        Args:
            history: daily usage history

        Returns:
            dict with monthly cost projection
        """
        if not history:
            return {"monthly_cost": 0.0}

        daily_costs = [h.get("cost_usd", 0) for h in history]
        avg_daily = mean(daily_costs)
        monthly = avg_daily * 30

        return {
            "avg_daily_cost": round(avg_daily, 4),
            "projected_monthly_cost": round(monthly, 2)
        }

    @staticmethod
    def calculate_forecast_accuracy(forecast: Dict[str, Any], actual: Dict[str, Any]) -> Dict[str, float]:
        """
        Score prediction accuracy.

        Args:
            forecast: forecasted values
            actual: actual observed values

        Returns:
            dict with accuracy score (0-100)
        """
        forecast_val = forecast.get("projected_tokens", 0) or forecast.get("projected_cost", 0)
        actual_val = actual.get("total_tokens", 0) or actual.get("cost_usd", 0)

        if actual_val == 0:
            return {"accuracy": 0.0}

        error_pct = abs((forecast_val - actual_val) / actual_val) * 100
        accuracy = max(0, 100 - error_pct)

        return {"accuracy": round(accuracy, 2), "error_pct": round(error_pct, 2)}

    @staticmethod
    def generate_usage_scenarios(history: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """
        Generate best/average/worst case projections.

        Args:
            history: historical usage data

        Returns:
            dict with scenario projections
        """
        if not history:
            return {"best": {}, "average": {}, "worst": {}}

        daily_tokens = [h.get("total_tokens", 0) for h in history]
        daily_costs = [h.get("cost_usd", 0) for h in history]

        avg_tokens = mean(daily_tokens)
        avg_cost = mean(daily_costs)

        # Best = -1 stdev, worst = +1 stdev
        std_tokens = stdev(daily_tokens) if len(daily_tokens) > 1 else 0
        std_cost = stdev(daily_costs) if len(daily_costs) > 1 else 0

        return {
            "best": {
                "daily_tokens": round(max(0, avg_tokens - std_tokens), 2),
                "daily_cost": round(max(0, avg_cost - std_cost), 4)
            },
            "average": {
                "daily_tokens": round(avg_tokens, 2),
                "daily_cost": round(avg_cost, 4)
            },
            "worst": {
                "daily_tokens": round(avg_tokens + std_tokens, 2),
                "daily_cost": round(avg_cost + std_cost, 4)
            }
        }


class BenchmarkReporter:
    """Generate comprehensive benchmark reports."""

    @staticmethod
    def run_full_benchmark(entries: List[Dict[str, Any]], plan: str) -> Dict[str, Any]:
        """
        Combine all benchmarks into one result.

        Args:
            entries: usage entries
            plan: plan name

        Returns:
            dict with all benchmark results
        """
        # Calculate totals
        total_tokens = sum(e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in entries)
        total_cost = sum(e.get("cost_usd", 0) for e in entries)
        total_messages = len(entries)

        usage = {
            "tokens_used": total_tokens,
            "cost_used": total_cost,
            "messages_used": total_messages
        }

        # Run benchmarks
        utilization = PlanUtilizationBenchmark.score_utilization(plan, usage)
        cost_per_token = CostPerformanceBenchmark.calculate_cost_per_token(entries)
        model_value = CostPerformanceBenchmark.benchmark_model_value(entries)
        cache_roi = CostPerformanceBenchmark.calculate_cache_roi(entries)

        return {
            "plan": plan,
            "total_usage": usage,
            "utilization": utilization,
            "cost_per_token": cost_per_token,
            "model_value": model_value,
            "cache_roi": cache_roi
        }

    @staticmethod
    def generate_report(benchmark_result: Dict[str, Any]) -> str:
        """
        Generate human-readable report.

        Args:
            benchmark_result: output from run_full_benchmark

        Returns:
            formatted report string
        """
        lines = []
        lines.append("=" * 60)
        lines.append("CLAUDE USAGE BENCHMARK REPORT")
        lines.append("=" * 60)

        plan = benchmark_result.get("plan", "unknown")
        usage = benchmark_result.get("total_usage", {})
        util = benchmark_result.get("utilization", {})

        lines.append(f"\nPlan: {plan.upper()}")
        lines.append(f"Total Tokens: {usage.get('tokens_used', 0):,}")
        lines.append(f"Total Cost: ${usage.get('cost_used', 0):.4f}")
        lines.append(f"Total Messages: {usage.get('messages_used', 0)}")

        lines.append("\nUtilization Scores:")
        lines.append(f"  Token: {util.get('token_utilization', 0):.2f}%")
        lines.append(f"  Cost: {util.get('cost_utilization', 0):.2f}%")
        lines.append(f"  Messages: {util.get('message_utilization', 0):.2f}%")
        lines.append(f"  Overall: {util.get('overall', 0):.2f}%")

        cache_roi = benchmark_result.get("cache_roi", {})
        lines.append(f"\nCache ROI: {cache_roi.get('roi_pct', 0):.2f}%")
        lines.append(f"Cache Savings: ${cache_roi.get('savings', 0):.4f}")

        lines.append("\n" + "=" * 60)

        return "\n".join(lines)

    @staticmethod
    def compare_periods(
        period1: List[Dict[str, Any]], period2: List[Dict[str, Any]], plan: str
    ) -> Dict[str, Any]:
        """
        Compare two time periods.

        Args:
            period1: first period entries
            period2: second period entries
            plan: plan name

        Returns:
            dict with period comparison
        """
        p1_result = BenchmarkReporter.run_full_benchmark(period1, plan)
        p2_result = BenchmarkReporter.run_full_benchmark(period2, plan)

        efficiency = CostPerformanceBenchmark.compare_cost_efficiency(period1, period2)

        return {
            "period1": p1_result,
            "period2": p2_result,
            "efficiency_comparison": efficiency
        }

    @staticmethod
    def generate_recommendations(benchmark_result: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Generate actionable recommendations.

        Args:
            benchmark_result: full benchmark result

        Returns:
            list of recommendation dicts
        """
        recommendations = []

        util = benchmark_result.get("utilization", {})
        overall = util.get("overall", 0)

        if overall < 50:
            recommendations.append({
                "type": "underutilization",
                "message": "Plan is underutilized (<50%). Consider downgrading to save costs.",
                "priority": "high"
            })
        elif overall > 90:
            recommendations.append({
                "type": "overutilization",
                "message": "Plan is highly utilized (>90%). Consider upgrading to avoid hitting limits.",
                "priority": "high"
            })

        cache_roi = benchmark_result.get("cache_roi", {})
        roi = cache_roi.get("roi_pct", 0)

        if roi > 50:
            recommendations.append({
                "type": "cache_optimization",
                "message": f"Cache ROI is strong ({roi:.1f}%). Continue caching strategies.",
                "priority": "medium"
            })
        elif roi < 0:
            recommendations.append({
                "type": "cache_warning",
                "message": "Cache ROI is negative. Review caching strategy.",
                "priority": "high"
            })

        return recommendations
