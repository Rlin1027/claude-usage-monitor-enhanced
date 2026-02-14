"""Advanced usage pattern and cost analysis for Claude usage data.

This module provides analyzers for detecting patterns, optimizing costs,
and identifying anomalies in Claude API usage.
"""

from typing import Dict, List, Any
from datetime import datetime
from collections import defaultdict
import statistics


# Pricing constants (per million tokens)
PRICING = {
    "claude-3-opus": {"input": 15.0, "output": 75.0},
    "claude-3-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-5-haiku": {"input": 0.25, "output": 1.25},
    "claude-sonnet-4": {"input": 3.0, "output": 15.0},
    "claude-opus-4": {"input": 15.0, "output": 75.0},
}


class UsagePatternAnalyzer:
    """Detect and analyze usage patterns from session data."""

    def analyze_sessions(self, sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze overall usage patterns across sessions.

        Args:
            sessions: List of session dicts with start_time, end_time, total_tokens, etc.

        Returns:
            Dict with peak_hours, avg_duration, model_distribution, session_count
        """
        if not sessions:
            return {
                "session_count": 0,
                "avg_duration_minutes": 0.0,
                "peak_hours": [],
                "model_distribution": {},
                "total_tokens": 0
            }

        hour_counts = defaultdict(int)
        durations = []
        model_counts = defaultdict(int)
        total_tokens = 0

        for session in sessions:
            # Parse start time for hour analysis
            if "start_time" in session:
                try:
                    dt = datetime.fromisoformat(session["start_time"].replace("Z", "+00:00"))
                    hour_counts[dt.hour] += 1
                except (ValueError, AttributeError):
                    pass

            if "duration_minutes" in session:
                durations.append(session["duration_minutes"])

            if "model" in session:
                model_counts[session["model"]] += 1

            if "total_tokens" in session:
                total_tokens += session["total_tokens"]

        # Find peak hours (top 3)
        peak_hours = sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        peak_hours = [{"hour": h, "count": c} for h, c in peak_hours]

        avg_duration = statistics.mean(durations) if durations else 0.0

        # Model distribution percentages
        total_sessions = len(sessions)
        model_dist = {
            model: {"count": count, "percentage": (count / total_sessions) * 100}
            for model, count in model_counts.items()
        }

        return {
            "session_count": total_sessions,
            "avg_duration_minutes": round(avg_duration, 2),
            "peak_hours": peak_hours,
            "model_distribution": model_dist,
            "total_tokens": total_tokens
        }

    def detect_burst_usage(self, sessions: List[Dict[str, Any]], threshold_tokens: int) -> List[Dict[str, Any]]:
        """Find sessions with token usage above threshold.

        Args:
            sessions: List of session dicts
            threshold_tokens: Minimum tokens to be considered a burst

        Returns:
            List of sessions exceeding threshold, with burst_ratio
        """
        if not sessions:
            return []

        avg_tokens = statistics.mean(
            s.get("total_tokens", 0) for s in sessions
        ) if sessions else 0

        bursts = []
        for session in sessions:
            tokens = session.get("total_tokens", 0)
            if tokens >= threshold_tokens:
                burst_ratio = tokens / avg_tokens if avg_tokens > 0 else 1.0
                bursts.append({
                    **session,
                    "burst_ratio": round(burst_ratio, 2)
                })

        return sorted(bursts, key=lambda x: x.get("total_tokens", 0), reverse=True)

    def calculate_session_efficiency(self, session: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate efficiency metrics for a single session.

        Args:
            session: Session dict with entries list

        Returns:
            Dict with output_input_ratio, cache_hit_rate, cost_per_1k_tokens
        """
        entries = session.get("entries", [])
        if not entries:
            return {
                "output_input_ratio": 0.0,
                "cache_hit_rate": 0.0,
                "cost_per_1k_tokens": 0.0,
                "total_tokens": 0
            }

        total_input = sum(e.get("input_tokens", 0) for e in entries)
        total_output = sum(e.get("output_tokens", 0) for e in entries)
        total_cache_creation = sum(e.get("cache_creation_tokens", 0) for e in entries)
        total_cache_read = sum(e.get("cache_read_tokens", 0) for e in entries)
        total_cost = sum(e.get("cost_usd", 0.0) for e in entries)

        output_input_ratio = total_output / total_input if total_input > 0 else 0.0

        total_cacheable = total_cache_creation + total_cache_read
        cache_hit_rate = (total_cache_read / total_cacheable) if total_cacheable > 0 else 0.0

        total_tokens = total_input + total_output + total_cache_creation + total_cache_read
        cost_per_1k = (total_cost / total_tokens * 1000) if total_tokens > 0 else 0.0

        return {
            "output_input_ratio": round(output_input_ratio, 3),
            "cache_hit_rate": round(cache_hit_rate, 3),
            "cost_per_1k_tokens": round(cost_per_1k, 6),
            "total_tokens": total_tokens
        }

    def analyze_daily_distribution(self, sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze usage distribution by hour of day.

        Args:
            sessions: List of session dicts

        Returns:
            Dict with hourly_buckets (0-23) showing token usage and session count
        """
        hourly_data = defaultdict(lambda: {"sessions": 0, "tokens": 0, "cost": 0.0})

        for session in sessions:
            if "start_time" not in session:
                continue

            try:
                dt = datetime.fromisoformat(session["start_time"].replace("Z", "+00:00"))
                hour = dt.hour

                hourly_data[hour]["sessions"] += 1
                hourly_data[hour]["tokens"] += session.get("total_tokens", 0)
                hourly_data[hour]["cost"] += session.get("cost_usd", 0.0)
            except (ValueError, AttributeError):
                continue

        # Convert to list format with all 24 hours
        hourly_buckets = []
        for hour in range(24):
            data = hourly_data[hour]
            hourly_buckets.append({
                "hour": hour,
                "sessions": data["sessions"],
                "tokens": data["tokens"],
                "cost_usd": round(data["cost"], 4)
            })

        return {"hourly_buckets": hourly_buckets}


class CostBreakdownAnalyzer:
    """Detailed cost analysis and projections."""

    def analyze_costs(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze total cost breakdown by model and token type.

        Args:
            entries: List of usage entry dicts

        Returns:
            Dict with total_cost, by_model, by_token_type breakdown
        """
        if not entries:
            return {
                "total_cost_usd": 0.0,
                "by_model": {},
                "by_token_type": {
                    "input": 0.0,
                    "output": 0.0,
                    "cache_creation": 0.0,
                    "cache_read": 0.0
                }
            }

        total_cost = sum(e.get("cost_usd", 0.0) for e in entries)
        model_costs = defaultdict(float)

        token_type_costs = {
            "input": 0.0,
            "output": 0.0,
            "cache_creation": 0.0,
            "cache_read": 0.0
        }

        for entry in entries:
            model = entry.get("model", "unknown")
            model_costs[model] += entry.get("cost_usd", 0.0)

            # Approximate token type costs (simplified)
            if model in PRICING:
                prices = PRICING[model]
                input_cost = entry.get("input_tokens", 0) / 1_000_000 * prices["input"]
                output_cost = entry.get("output_tokens", 0) / 1_000_000 * prices["output"]
                cache_creation_cost = entry.get("cache_creation_tokens", 0) / 1_000_000 * prices["input"] * 1.25
                cache_read_cost = entry.get("cache_read_tokens", 0) / 1_000_000 * prices["input"] * 0.1

                token_type_costs["input"] += input_cost
                token_type_costs["output"] += output_cost
                token_type_costs["cache_creation"] += cache_creation_cost
                token_type_costs["cache_read"] += cache_read_cost

        # Calculate percentages
        by_model = {}
        for model, cost in model_costs.items():
            by_model[model] = {
                "cost_usd": round(cost, 4),
                "percentage": round((cost / total_cost * 100), 2) if total_cost > 0 else 0.0
            }

        # Round token type costs
        token_type_costs = {k: round(v, 4) for k, v in token_type_costs.items()}

        return {
            "total_cost_usd": round(total_cost, 4),
            "by_model": by_model,
            "by_token_type": token_type_costs
        }

    def calculate_cost_per_task(self, entries: List[Dict[str, Any]], task_count: int) -> Dict[str, Any]:
        """Calculate average cost per task/session.

        Args:
            entries: List of usage entries
            task_count: Number of tasks/sessions

        Returns:
            Dict with avg_cost_per_task, total_cost, task_count
        """
        if task_count <= 0:
            return {
                "avg_cost_per_task": 0.0,
                "total_cost_usd": 0.0,
                "task_count": 0
            }

        total_cost = sum(e.get("cost_usd", 0.0) for e in entries)
        avg_cost = total_cost / task_count

        return {
            "avg_cost_per_task": round(avg_cost, 6),
            "total_cost_usd": round(total_cost, 4),
            "task_count": task_count
        }

    def analyze_cache_savings(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate cost savings from cache usage.

        Args:
            entries: List of usage entries

        Returns:
            Dict with actual_cost, no_cache_cost, savings_usd, savings_percentage
        """
        actual_cost = sum(e.get("cost_usd", 0.0) for e in entries)

        # Calculate what it would cost without cache (treating cache_read as input)
        no_cache_cost = 0.0
        for entry in entries:
            model = entry.get("model", "")
            if model not in PRICING:
                continue

            prices = PRICING[model]

            # No-cache scenario: all cache_read becomes input
            input_tokens = entry.get("input_tokens", 0) + entry.get("cache_read_tokens", 0)
            output_tokens = entry.get("output_tokens", 0)
            cache_creation = entry.get("cache_creation_tokens", 0)

            cost = (
                input_tokens / 1_000_000 * prices["input"] +
                output_tokens / 1_000_000 * prices["output"] +
                cache_creation / 1_000_000 * prices["input"] * 1.25
            )
            no_cache_cost += cost

        savings = no_cache_cost - actual_cost
        savings_pct = (savings / no_cache_cost * 100) if no_cache_cost > 0 else 0.0

        return {
            "actual_cost_usd": round(actual_cost, 4),
            "no_cache_cost_usd": round(no_cache_cost, 4),
            "savings_usd": round(savings, 4),
            "savings_percentage": round(savings_pct, 2)
        }

    def project_monthly_cost(self, entries: List[Dict[str, Any]], days_in_period: int) -> Dict[str, Any]:
        """Project monthly cost from a sample period.

        Args:
            entries: List of usage entries
            days_in_period: Number of days the entries span

        Returns:
            Dict with projected_monthly_cost, daily_avg, period_cost
        """
        if days_in_period <= 0:
            return {
                "projected_monthly_cost_usd": 0.0,
                "daily_avg_cost_usd": 0.0,
                "period_cost_usd": 0.0,
                "days_in_period": 0
            }

        period_cost = sum(e.get("cost_usd", 0.0) for e in entries)
        daily_avg = period_cost / days_in_period
        monthly_projection = daily_avg * 30

        return {
            "projected_monthly_cost_usd": round(monthly_projection, 2),
            "daily_avg_cost_usd": round(daily_avg, 4),
            "period_cost_usd": round(period_cost, 4),
            "days_in_period": days_in_period
        }


class ModelMixAnalyzer:
    """Analyze model usage distribution and efficiency."""

    def analyze_model_distribution(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate percentage distribution of model usage.

        Args:
            entries: List of usage entries

        Returns:
            Dict with per-model usage counts, tokens, and percentages
        """
        if not entries:
            return {"total_entries": 0, "models": {}}

        model_stats = defaultdict(lambda: {"count": 0, "tokens": 0, "cost": 0.0})
        total_tokens = 0

        for entry in entries:
            model = entry.get("model", "unknown")
            tokens = (
                entry.get("input_tokens", 0) +
                entry.get("output_tokens", 0) +
                entry.get("cache_creation_tokens", 0) +
                entry.get("cache_read_tokens", 0)
            )

            model_stats[model]["count"] += 1
            model_stats[model]["tokens"] += tokens
            model_stats[model]["cost"] += entry.get("cost_usd", 0.0)
            total_tokens += tokens

        # Calculate percentages
        models = {}
        for model, stats in model_stats.items():
            models[model] = {
                "count": stats["count"],
                "tokens": stats["tokens"],
                "cost_usd": round(stats["cost"], 4),
                "percentage_by_count": round(stats["count"] / len(entries) * 100, 2),
                "percentage_by_tokens": round(stats["tokens"] / total_tokens * 100, 2) if total_tokens > 0 else 0.0
            }

        return {
            "total_entries": len(entries),
            "models": models
        }

    def calculate_model_efficiency(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate cost-effectiveness score per model.

        Efficiency = output_tokens / cost_usd (higher is better)

        Args:
            entries: List of usage entries

        Returns:
            Dict with per-model efficiency scores
        """
        model_stats = defaultdict(lambda: {"output_tokens": 0, "cost": 0.0})

        for entry in entries:
            model = entry.get("model", "unknown")
            model_stats[model]["output_tokens"] += entry.get("output_tokens", 0)
            model_stats[model]["cost"] += entry.get("cost_usd", 0.0)

        efficiency = {}
        for model, stats in model_stats.items():
            score = stats["output_tokens"] / stats["cost"] if stats["cost"] > 0 else 0.0
            efficiency[model] = {
                "output_tokens": stats["output_tokens"],
                "cost_usd": round(stats["cost"], 4),
                "efficiency_score": round(score, 2)
            }

        return efficiency

    def recommend_model_mix(self, entries: List[Dict[str, Any]], budget: float) -> Dict[str, Any]:
        """Suggest optimal model distribution for a budget.

        Args:
            entries: List of usage entries for pattern analysis
            budget: Monthly budget in USD

        Returns:
            Dict with recommended model percentages and expected usage
        """
        # Analyze current efficiency
        efficiency = self.calculate_model_efficiency(entries)

        # Sort by efficiency (best first)
        sorted_models = sorted(
            efficiency.items(),
            key=lambda x: x[1]["efficiency_score"],
            reverse=True
        )

        if not sorted_models:
            return {
                "budget_usd": budget,
                "recommendations": {},
                "expected_output_tokens": 0
            }

        # Simple strategy: allocate more to efficient models
        total_score = sum(e[1]["efficiency_score"] for e in sorted_models)

        recommendations = {}
        expected_output = 0

        for model, stats in sorted_models:
            if total_score > 0:
                percentage = (stats["efficiency_score"] / total_score) * 100
                allocated_budget = budget * percentage / 100
                expected_tokens = allocated_budget * stats["efficiency_score"]
            else:
                percentage = 100 / len(sorted_models)
                allocated_budget = budget / len(sorted_models)
                expected_tokens = 0

            recommendations[model] = {
                "percentage": round(percentage, 2),
                "allocated_budget_usd": round(allocated_budget, 2),
                "expected_output_tokens": int(expected_tokens)
            }
            expected_output += expected_tokens

        return {
            "budget_usd": budget,
            "recommendations": recommendations,
            "expected_output_tokens": int(expected_output)
        }

    def compare_model_costs(self, token_count: int, models: List[str]) -> Dict[str, Any]:
        """Compare costs for the same token count across models.

        Args:
            token_count: Number of tokens (split 50/50 input/output)
            models: List of model names to compare

        Returns:
            Dict with per-model cost comparison
        """
        input_tokens = token_count // 2
        output_tokens = token_count - input_tokens

        comparison = {}
        for model in models:
            if model not in PRICING:
                comparison[model] = {
                    "cost_usd": 0.0,
                    "error": "Unknown model"
                }
                continue

            prices = PRICING[model]
            cost = (
                input_tokens / 1_000_000 * prices["input"] +
                output_tokens / 1_000_000 * prices["output"]
            )

            comparison[model] = {
                "cost_usd": round(cost, 6),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens
            }

        return {
            "token_count": token_count,
            "comparison": comparison
        }


class TokenEfficiencyAnalyzer:
    """Analyze token usage efficiency and optimization potential."""

    def analyze_token_ratios(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate token usage ratios.

        Args:
            entries: List of usage entries

        Returns:
            Dict with input/output/cache token ratios
        """
        total_input = sum(e.get("input_tokens", 0) for e in entries)
        total_output = sum(e.get("output_tokens", 0) for e in entries)
        total_cache_creation = sum(e.get("cache_creation_tokens", 0) for e in entries)
        total_cache_read = sum(e.get("cache_read_tokens", 0) for e in entries)

        total = total_input + total_output + total_cache_creation + total_cache_read

        if total == 0:
            return {
                "input_ratio": 0.0,
                "output_ratio": 0.0,
                "cache_creation_ratio": 0.0,
                "cache_read_ratio": 0.0,
                "total_tokens": 0
            }

        return {
            "input_ratio": round(total_input / total, 3),
            "output_ratio": round(total_output / total, 3),
            "cache_creation_ratio": round(total_cache_creation / total, 3),
            "cache_read_ratio": round(total_cache_read / total, 3),
            "total_tokens": total
        }

    def detect_wasteful_patterns(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Find entries with poor token efficiency.

        Wasteful = very high input/output ratio (>10:1) or high cost per output token

        Args:
            entries: List of usage entries

        Returns:
            List of entries with wasteful_score and reason
        """
        wasteful = []

        for entry in entries:
            input_tokens = entry.get("input_tokens", 0)
            output_tokens = entry.get("output_tokens", 0)
            cost = entry.get("cost_usd", 0.0)

            reasons = []
            score = 0

            # High input/output ratio
            if output_tokens > 0:
                ratio = input_tokens / output_tokens
                if ratio > 10:
                    reasons.append(f"High input/output ratio: {ratio:.1f}:1")
                    score += ratio

            # High cost per output token
            if output_tokens > 0:
                cost_per_1k_output = (cost / output_tokens) * 1000
                if cost_per_1k_output > 0.05:  # Arbitrary threshold
                    reasons.append(f"High cost per 1k output: ${cost_per_1k_output:.4f}")
                    score += cost_per_1k_output * 100

            # Very low output
            if output_tokens < 50 and input_tokens > 1000:
                reasons.append(f"Very low output: {output_tokens} tokens")
                score += 10

            if reasons:
                wasteful.append({
                    **entry,
                    "wasteful_score": round(score, 2),
                    "reasons": reasons
                })

        return sorted(wasteful, key=lambda x: x["wasteful_score"], reverse=True)

    def calculate_cache_effectiveness(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze cache hit rates and effectiveness.

        Args:
            entries: List of usage entries

        Returns:
            Dict with cache metrics
        """
        total_cache_creation = sum(e.get("cache_creation_tokens", 0) for e in entries)
        total_cache_read = sum(e.get("cache_read_tokens", 0) for e in entries)

        total_cacheable = total_cache_creation + total_cache_read
        hit_rate = (total_cache_read / total_cacheable) if total_cacheable > 0 else 0.0

        # Calculate cost impact
        entries_with_cache = [e for e in entries if e.get("cache_read_tokens", 0) > 0]
        cache_usage_rate = len(entries_with_cache) / len(entries) if entries else 0.0

        return {
            "cache_hit_rate": round(hit_rate, 3),
            "cache_usage_rate": round(cache_usage_rate, 3),
            "total_cache_creation_tokens": total_cache_creation,
            "total_cache_read_tokens": total_cache_read,
            "entries_with_cache": len(entries_with_cache),
            "total_entries": len(entries)
        }

    def estimate_optimization_potential(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Estimate potential savings from optimization.

        Args:
            entries: List of usage entries

        Returns:
            Dict with optimization recommendations and potential savings
        """
        current_cost = sum(e.get("cost_usd", 0.0) for e in entries)

        # Analyze wasteful patterns
        wasteful = self.detect_wasteful_patterns(entries)
        wasteful_cost = sum(e.get("cost_usd", 0.0) for e in wasteful)

        # Estimate cache improvement potential
        cache_metrics = self.calculate_cache_effectiveness(entries)
        current_hit_rate = cache_metrics["cache_hit_rate"]

        # If hit rate is low, estimate savings from better caching
        potential_cache_savings = 0.0
        if current_hit_rate < 0.5:  # Below 50% hit rate
            # Assume we could get to 70% hit rate
            cache_creation_cost = sum(
                e.get("cache_creation_tokens", 0) / 1_000_000 *
                PRICING.get(e.get("model", ""), {}).get("input", 3.0) * 1.25
                for e in entries if e.get("model") in PRICING
            )
            potential_cache_savings = cache_creation_cost * 0.2  # 20% improvement

        # Model optimization: if using expensive models inefficiently
        model_dist = defaultdict(lambda: {"cost": 0.0, "output": 0})
        for entry in entries:
            model = entry.get("model", "")
            model_dist[model]["cost"] += entry.get("cost_usd", 0.0)
            model_dist[model]["output"] += entry.get("output_tokens", 0)

        potential_model_savings = 0.0
        if "claude-3-opus" in model_dist or "claude-opus-4" in model_dist:
            opus_cost = model_dist.get("claude-3-opus", {}).get("cost", 0.0) + \
                       model_dist.get("claude-opus-4", {}).get("cost", 0.0)
            # Assume 30% could be done with Sonnet
            potential_model_savings = opus_cost * 0.3 * 0.8  # 80% cost reduction

        total_potential_savings = wasteful_cost * 0.5 + potential_cache_savings + potential_model_savings
        savings_percentage = (total_potential_savings / current_cost * 100) if current_cost > 0 else 0.0

        return {
            "current_cost_usd": round(current_cost, 4),
            "potential_savings_usd": round(total_potential_savings, 4),
            "savings_percentage": round(savings_percentage, 2),
            "recommendations": {
                "reduce_wasteful_requests": round(wasteful_cost * 0.5, 4),
                "improve_caching": round(potential_cache_savings, 4),
                "optimize_model_selection": round(potential_model_savings, 4)
            },
            "wasteful_entries_count": len(wasteful)
        }


class AnomalyDetector:
    """Detect unusual usage patterns and generate alerts."""

    def detect_cost_anomalies(self, entries: List[Dict[str, Any]], std_multiplier: float = 2.0) -> List[Dict[str, Any]]:
        """Find entries with abnormally high costs.

        Args:
            entries: List of usage entries
            std_multiplier: How many standard deviations above mean is anomalous

        Returns:
            List of anomalous entries with z_score
        """
        if len(entries) < 3:
            return []

        costs = [e.get("cost_usd", 0.0) for e in entries]
        mean_cost = statistics.mean(costs)

        try:
            std_cost = statistics.stdev(costs)
        except statistics.StatisticsError:
            return []

        if std_cost == 0:
            return []

        threshold = mean_cost + (std_multiplier * std_cost)

        anomalies = []
        for entry in entries:
            cost = entry.get("cost_usd", 0.0)
            if cost > threshold:
                z_score = (cost - mean_cost) / std_cost
                anomalies.append({
                    **entry,
                    "z_score": round(z_score, 2),
                    "mean_cost": round(mean_cost, 6),
                    "threshold": round(threshold, 6)
                })

        return sorted(anomalies, key=lambda x: x["z_score"], reverse=True)

    def detect_token_anomalies(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Find entries with unusual token counts.

        Args:
            entries: List of usage entries

        Returns:
            List of entries with anomalous token usage
        """
        if len(entries) < 3:
            return []

        total_tokens = []
        for e in entries:
            tokens = (
                e.get("input_tokens", 0) +
                e.get("output_tokens", 0) +
                e.get("cache_creation_tokens", 0) +
                e.get("cache_read_tokens", 0)
            )
            total_tokens.append(tokens)

        mean_tokens = statistics.mean(total_tokens)

        try:
            std_tokens = statistics.stdev(total_tokens)
        except statistics.StatisticsError:
            return []

        if std_tokens == 0:
            return []

        threshold = mean_tokens + (2.0 * std_tokens)

        anomalies = []
        for i, entry in enumerate(entries):
            if total_tokens[i] > threshold:
                z_score = (total_tokens[i] - mean_tokens) / std_tokens
                anomalies.append({
                    **entry,
                    "total_tokens": total_tokens[i],
                    "z_score": round(z_score, 2),
                    "mean_tokens": int(mean_tokens)
                })

        return sorted(anomalies, key=lambda x: x["total_tokens"], reverse=True)

    def detect_pattern_changes(self, sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect shifts in usage patterns over time.

        Compares first half vs second half of session data.

        Args:
            sessions: List of session dicts with timestamps

        Returns:
            Dict with pattern change analysis
        """
        if len(sessions) < 4:
            return {
                "change_detected": False,
                "reason": "Insufficient data for comparison"
            }

        # Sort by start_time
        sorted_sessions = sorted(
            sessions,
            key=lambda s: s.get("start_time", "")
        )

        mid_point = len(sorted_sessions) // 2
        first_half = sorted_sessions[:mid_point]
        second_half = sorted_sessions[mid_point:]

        # Compare metrics
        first_avg_cost = statistics.mean(s.get("cost_usd", 0.0) for s in first_half)
        second_avg_cost = statistics.mean(s.get("cost_usd", 0.0) for s in second_half)

        first_avg_tokens = statistics.mean(s.get("total_tokens", 0) for s in first_half)
        second_avg_tokens = statistics.mean(s.get("total_tokens", 0) for s in second_half)

        cost_change_pct = ((second_avg_cost - first_avg_cost) / first_avg_cost * 100) if first_avg_cost > 0 else 0.0
        token_change_pct = ((second_avg_tokens - first_avg_tokens) / first_avg_tokens * 100) if first_avg_tokens > 0 else 0.0

        # Significant change threshold: 30%
        significant_change = abs(cost_change_pct) > 30 or abs(token_change_pct) > 30

        return {
            "change_detected": significant_change,
            "first_half_avg_cost": round(first_avg_cost, 4),
            "second_half_avg_cost": round(second_avg_cost, 4),
            "cost_change_percentage": round(cost_change_pct, 2),
            "first_half_avg_tokens": int(first_avg_tokens),
            "second_half_avg_tokens": int(second_avg_tokens),
            "token_change_percentage": round(token_change_pct, 2),
            "sessions_compared": len(sorted_sessions)
        }

    def generate_alerts(self, entries: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Generate actionable alerts for concerning patterns.

        Args:
            entries: List of usage entries

        Returns:
            List of alert dicts with severity, category, message
        """
        alerts = []

        # Check total cost
        total_cost = sum(e.get("cost_usd", 0.0) for e in entries)
        if total_cost > 50:
            alerts.append({
                "severity": "high",
                "category": "cost",
                "message": f"Total cost ${total_cost:.2f} exceeds $50 threshold"
            })
        elif total_cost > 20:
            alerts.append({
                "severity": "medium",
                "category": "cost",
                "message": f"Total cost ${total_cost:.2f} approaching $20 warning level"
            })

        # Check for cost anomalies
        cost_anomalies = self.detect_cost_anomalies(entries)
        if len(cost_anomalies) > 0:
            alerts.append({
                "severity": "medium",
                "category": "anomaly",
                "message": f"Found {len(cost_anomalies)} cost anomalies requiring review"
            })

        # Check cache effectiveness
        analyzer = TokenEfficiencyAnalyzer()
        cache_metrics = analyzer.calculate_cache_effectiveness(entries)

        if cache_metrics["cache_hit_rate"] < 0.3 and cache_metrics["total_cache_creation_tokens"] > 0:
            alerts.append({
                "severity": "low",
                "category": "efficiency",
                "message": f"Low cache hit rate: {cache_metrics['cache_hit_rate']:.1%}, consider optimization"
            })

        # Check wasteful patterns
        wasteful = analyzer.detect_wasteful_patterns(entries)
        if len(wasteful) > len(entries) * 0.2:  # More than 20% wasteful
            alerts.append({
                "severity": "medium",
                "category": "efficiency",
                "message": f"{len(wasteful)} wasteful entries detected ({len(wasteful)/len(entries):.1%} of total)"
            })

        # Check model distribution
        opus_count = sum(1 for e in entries if "opus" in e.get("model", "").lower())
        if opus_count > len(entries) * 0.5:
            alerts.append({
                "severity": "low",
                "category": "optimization",
                "message": f"High Opus usage: {opus_count}/{len(entries)} entries, consider cheaper models"
            })

        return alerts
