"""Optimization module for Claude Usage Monitor.

Provides intelligent optimization strategies for plan selection, cost reduction,
usage scheduling, model routing, and budget planning.
"""

from typing import Dict, List, Any
from datetime import datetime


# Plan limits
PLANS = {
    "pro": {
        "tokens": 19_000,
        "cost": 18.0,
        "messages": 250,
        "name": "Pro"
    },
    "max5": {
        "tokens": 88_000,
        "cost": 35.0,
        "messages": 1000,
        "name": "Max 5"
    },
    "max20": {
        "tokens": 220_000,
        "cost": 140.0,
        "messages": 2000,
        "name": "Max 20"
    }
}

# Model pricing per MTok (million tokens)
MODEL_PRICING = {
    "opus": {"input": 15.0, "output": 75.0},
    "sonnet": {"input": 3.0, "output": 15.0},
    "haiku": {"input": 0.25, "output": 1.25}
}

# Cache pricing multipliers
CACHE_CREATION_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1


def _get_model_type(model: str) -> str:
    """Extract model type from full model name."""
    model_lower = model.lower()
    if "opus" in model_lower:
        return "opus"
    elif "sonnet" in model_lower:
        return "sonnet"
    elif "haiku" in model_lower:
        return "haiku"
    return "sonnet"  # default


class PlanOptimizer:
    """Recommend optimal subscription plan based on usage patterns."""

    def recommend_plan(self, monthly_usage: Dict[str, float]) -> Dict[str, Any]:
        """Recommend best plan based on token/cost/message usage.

        Args:
            monthly_usage: {"tokens": X, "cost": Y, "messages": Z}

        Returns:
            {"recommended": plan_name, "reason": str, "savings": float}
        """
        tokens = monthly_usage.get("tokens", 0)
        cost = monthly_usage.get("cost", 0)
        messages = monthly_usage.get("messages", 0)

        # Find cheapest plan that fits usage
        best_plan = None
        best_cost = float('inf')
        reason_parts = []

        for plan_key, plan_data in PLANS.items():
            if (tokens <= plan_data["tokens"] and
                messages <= plan_data["messages"]):
                if plan_data["cost"] < best_cost:
                    best_cost = plan_data["cost"]
                    best_plan = plan_key

        if best_plan is None:
            # No plan fits, recommend max20
            best_plan = "max20"
            reason_parts.append("usage exceeds all plans")
        else:
            if tokens > PLANS["pro"]["tokens"]:
                reason_parts.append("token usage")
            if messages > PLANS["pro"]["messages"]:
                reason_parts.append("message count")
            if not reason_parts:
                reason_parts.append("fits within limits")

        savings = cost - PLANS[best_plan]["cost"]

        return {
            "recommended": best_plan,
            "reason": ", ".join(reason_parts),
            "savings": max(0, savings)
        }

    def compare_plans(self, monthly_usage: Dict[str, float]) -> Dict[str, Any]:
        """Side-by-side plan comparison with cost at each tier.

        Args:
            monthly_usage: {"tokens": X, "cost": Y, "messages": Z}

        Returns:
            {"plans": [{name, cost, fit, overage}], "best": plan_name}
        """
        tokens = monthly_usage.get("tokens", 0)
        messages = monthly_usage.get("messages", 0)

        plans_comparison = []
        for plan_key, plan_data in PLANS.items():
            token_fit = tokens <= plan_data["tokens"]
            message_fit = messages <= plan_data["messages"]
            fits = token_fit and message_fit

            token_overage = max(0, tokens - plan_data["tokens"])
            message_overage = max(0, messages - plan_data["messages"])

            plans_comparison.append({
                "name": plan_key,
                "cost": plan_data["cost"],
                "fit": fits,
                "token_overage": token_overage,
                "message_overage": message_overage
            })

        # Best = cheapest that fits
        fitting = [p for p in plans_comparison if p["fit"]]
        best = min(fitting, key=lambda x: x["cost"])["name"] if fitting else "max20"

        return {
            "plans": plans_comparison,
            "best": best
        }

    def estimate_plan_utilization(self, plan: str, monthly_usage: Dict[str, float]) -> Dict[str, Any]:
        """Calculate how much of plan limits are used.

        Args:
            plan: "pro", "max5", or "max20"
            monthly_usage: {"tokens": X, "messages": Z}

        Returns:
            {"token_utilization": 0.0-1.0+, "message_utilization": 0.0-1.0+, "bottleneck": str}
        """
        plan_data = PLANS.get(plan, PLANS["pro"])
        tokens = monthly_usage.get("tokens", 0)
        messages = monthly_usage.get("messages", 0)

        token_util = tokens / plan_data["tokens"]
        message_util = messages / plan_data["messages"]

        bottleneck = "tokens" if token_util > message_util else "messages"

        return {
            "token_utilization": token_util,
            "message_utilization": message_util,
            "bottleneck": bottleneck
        }

    def detect_plan_mismatch(self, plan: str, monthly_usage: Dict[str, float]) -> Dict[str, Any]:
        """Detect if user is on wrong plan.

        Args:
            plan: current plan
            monthly_usage: {"tokens": X, "messages": Z}

        Returns:
            {"mismatch": bool, "recommended": plan_name, "reason": str}
        """
        recommended_result = self.recommend_plan(monthly_usage)
        recommended = recommended_result["recommended"]

        mismatch = recommended != plan
        reason = ""

        if mismatch:
            if PLANS[recommended]["cost"] < PLANS[plan]["cost"]:
                reason = "overprovisioned - could save money"
            else:
                reason = "underprovisioned - exceeding limits"
        else:
            reason = "optimal plan"

        return {
            "mismatch": mismatch,
            "recommended": recommended,
            "reason": reason
        }


class CostOptimizer:
    """Minimize costs while maintaining quality."""

    def optimize_model_selection(self, task_type: str, budget: float) -> Dict[str, Any]:
        """Recommend cheapest model for task type.

        Args:
            task_type: "simple", "standard", "complex"
            budget: max cost in USD

        Returns:
            {"model": str, "estimated_cost": float, "reason": str}
        """
        # Task type -> recommended models (in order of preference)
        task_models = {
            "simple": ["haiku", "sonnet", "opus"],
            "standard": ["sonnet", "haiku", "opus"],
            "complex": ["opus", "sonnet", "haiku"]
        }

        models = task_models.get(task_type, ["sonnet", "haiku", "opus"])

        # Estimate cost for 1000 input + 500 output tokens
        for model in models:
            pricing = MODEL_PRICING[model]
            cost = (1000 * pricing["input"] / 1_000_000 +
                   500 * pricing["output"] / 1_000_000)

            if cost <= budget:
                return {
                    "model": model,
                    "estimated_cost": cost,
                    "reason": f"fits budget for {task_type} task"
                }

        # None fit budget, return cheapest
        return {
            "model": "haiku",
            "estimated_cost": (1000 * 0.25 + 500 * 1.25) / 1_000_000,
            "reason": "budget constrained"
        }

    def calculate_savings_potential(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate how much could be saved with different models.

        Args:
            entries: list of usage entries with model and tokens

        Returns:
            {"current_cost": float, "optimized_cost": float, "savings": float, "recommendations": list}
        """
        current_cost = sum(e.get("cost_usd", 0) for e in entries)

        recommendations = []
        optimized_cost = 0.0

        for entry in entries:
            model_type = _get_model_type(entry.get("model", "sonnet"))
            input_tokens = entry.get("input_tokens", 0)
            output_tokens = entry.get("output_tokens", 0)

            # If using opus, suggest sonnet
            if model_type == "opus":
                sonnet_pricing = MODEL_PRICING["sonnet"]
                new_cost = (input_tokens * sonnet_pricing["input"] / 1_000_000 +
                           output_tokens * sonnet_pricing["output"] / 1_000_000)
                optimized_cost += new_cost
                recommendations.append({
                    "from": "opus",
                    "to": "sonnet",
                    "savings": entry.get("cost_usd", 0) - new_cost
                })
            elif model_type == "sonnet":
                # Keep sonnet
                optimized_cost += entry.get("cost_usd", 0)
            else:
                # Keep haiku
                optimized_cost += entry.get("cost_usd", 0)

        return {
            "current_cost": current_cost,
            "optimized_cost": optimized_cost,
            "savings": current_cost - optimized_cost,
            "recommendations": recommendations
        }

    def recommend_cache_strategy(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Caching recommendations to reduce costs.

        Args:
            entries: usage entries

        Returns:
            {"cache_enabled": bool, "potential_savings": float, "strategy": str}
        """
        total_input = sum(e.get("input_tokens", 0) for e in entries)
        total_cache_creation = sum(e.get("cache_creation_tokens", 0) for e in entries)
        total_cache_read = sum(e.get("cache_read_tokens", 0) for e in entries)

        cache_enabled = total_cache_creation > 0 or total_cache_read > 0

        if not cache_enabled and total_input > 50000:
            # Estimate 40% of input could be cached across entries
            cacheable = total_input * 0.4
            # Savings = input cost - (cache creation + cache read)
            # Assume 30% cache creation, 70% cache reads
            avg_input_price = 3.0  # sonnet baseline
            potential_savings = (cacheable * avg_input_price / 1_000_000 -
                               (cacheable * 0.3 * avg_input_price * CACHE_CREATION_MULTIPLIER / 1_000_000 +
                                cacheable * 0.7 * avg_input_price * CACHE_READ_MULTIPLIER / 1_000_000))

            return {
                "cache_enabled": False,
                "potential_savings": potential_savings,
                "strategy": "enable prompt caching for repeated contexts"
            }

        return {
            "cache_enabled": cache_enabled,
            "potential_savings": 0.0,
            "strategy": "caching already active" if cache_enabled else "usage too low for caching"
        }

    def create_budget_plan(self, monthly_budget: float, task_mix: Dict[str, float]) -> Dict[str, Any]:
        """Allocate budget across task types.

        Args:
            monthly_budget: total monthly budget USD
            task_mix: {"simple": 0.4, "standard": 0.4, "complex": 0.2}

        Returns:
            {"allocations": {task_type: budget}, "estimated_usage": {task_type: message_count}}
        """
        allocations = {}
        estimated_usage = {}

        # Cost per message by task type (rough estimates)
        cost_per_message = {
            "simple": 0.001,   # haiku
            "standard": 0.01,  # sonnet
            "complex": 0.05    # opus
        }

        for task_type, proportion in task_mix.items():
            budget_allocation = monthly_budget * proportion
            allocations[task_type] = budget_allocation

            msg_cost = cost_per_message.get(task_type, 0.01)
            estimated_usage[task_type] = int(budget_allocation / msg_cost)

        return {
            "allocations": allocations,
            "estimated_usage": estimated_usage
        }


class UsageScheduler:
    """Optimize usage timing within 5-hour blocks."""

    def plan_session_schedule(self, daily_tasks: List[Dict[str, Any]], plan: str) -> Dict[str, Any]:
        """Distribute tasks across 5-hour blocks.

        Args:
            daily_tasks: [{"name": str, "estimated_tokens": int, "priority": int}]
            plan: subscription plan

        Returns:
            {"blocks": [{tasks: [...], total_tokens: X}], "utilization": float}
        """
        plan_data = PLANS.get(plan, PLANS["pro"])
        block_limit = plan_data["tokens"]

        # Sort by priority (higher first)
        sorted_tasks = sorted(daily_tasks, key=lambda x: x.get("priority", 0), reverse=True)

        blocks = []
        current_block = {"tasks": [], "total_tokens": 0}

        for task in sorted_tasks:
            tokens = task.get("estimated_tokens", 0)

            if current_block["total_tokens"] + tokens > block_limit:
                # Start new block
                if current_block["tasks"]:
                    blocks.append(current_block)
                current_block = {"tasks": [], "total_tokens": 0}

            current_block["tasks"].append(task)
            current_block["total_tokens"] += tokens

        if current_block["tasks"]:
            blocks.append(current_block)

        avg_util = sum(b["total_tokens"] for b in blocks) / (len(blocks) * block_limit) if blocks else 0

        return {
            "blocks": blocks,
            "utilization": avg_util
        }

    def estimate_block_capacity(self, plan: str, current_usage: Dict[str, float]) -> Dict[str, Any]:
        """Calculate remaining capacity in current block.

        Args:
            plan: subscription plan
            current_usage: {"tokens": X, "messages": Y}

        Returns:
            {"remaining_tokens": int, "remaining_messages": int, "percent_used": float}
        """
        plan_data = PLANS.get(plan, PLANS["pro"])
        used_tokens = current_usage.get("tokens", 0)
        used_messages = current_usage.get("messages", 0)

        remaining_tokens = max(0, plan_data["tokens"] - used_tokens)
        remaining_messages = max(0, plan_data["messages"] - used_messages)

        token_percent = used_tokens / plan_data["tokens"]
        message_percent = used_messages / plan_data["messages"]
        percent_used = max(token_percent, message_percent)

        return {
            "remaining_tokens": remaining_tokens,
            "remaining_messages": remaining_messages,
            "percent_used": percent_used
        }

    def recommend_task_order(self, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Order tasks by cost-efficiency.

        Args:
            tasks: [{"name": str, "estimated_cost": float, "value": float}]

        Returns:
            Sorted list by value/cost ratio descending
        """
        def efficiency(task):
            cost = task.get("estimated_cost", 1.0)
            value = task.get("value", 1.0)
            return value / cost if cost > 0 else 0

        return sorted(tasks, key=efficiency, reverse=True)

    def detect_limit_risk(self, current_usage: Dict[str, float], plan: str) -> Dict[str, Any]:
        """Check risk of hitting limits.

        Args:
            current_usage: {"tokens": X, "messages": Y}
            plan: subscription plan

        Returns:
            {"risk_level": "low/medium/high", "reason": str, "recommendation": str}
        """
        capacity = self.estimate_block_capacity(plan, current_usage)
        percent_used = capacity["percent_used"]

        if percent_used >= 0.9:
            return {
                "risk_level": "high",
                "reason": "over 90% of block limit used",
                "recommendation": "defer non-critical tasks"
            }
        elif percent_used >= 0.7:
            return {
                "risk_level": "medium",
                "reason": "over 70% of block limit used",
                "recommendation": "prioritize essential tasks"
            }
        else:
            return {
                "risk_level": "low",
                "reason": "under 70% of block limit used",
                "recommendation": "normal usage"
            }


class ModelRouter:
    """Smart model routing for different task types."""

    def route_task(self, task_type: str, complexity: str, budget_remaining: float) -> Dict[str, Any]:
        """Choose best model for task.

        Args:
            task_type: "code", "analysis", "chat"
            complexity: "low", "medium", "high"
            budget_remaining: remaining budget USD

        Returns:
            {"model": str, "reason": str, "estimated_cost": float}
        """
        # Routing matrix
        routing = {
            ("code", "low"): "haiku",
            ("code", "medium"): "sonnet",
            ("code", "high"): "opus",
            ("analysis", "low"): "haiku",
            ("analysis", "medium"): "sonnet",
            ("analysis", "high"): "opus",
            ("chat", "low"): "haiku",
            ("chat", "medium"): "sonnet",
            ("chat", "high"): "sonnet",
        }

        model = routing.get((task_type, complexity), "sonnet")

        # Estimate cost (1000 input + 500 output)
        pricing = MODEL_PRICING[model]
        estimated_cost = (1000 * pricing["input"] / 1_000_000 +
                         500 * pricing["output"] / 1_000_000)

        # Downgrade if over budget
        while estimated_cost > budget_remaining:
            if model == "opus":
                model = "sonnet"
            elif model == "sonnet":
                model = "haiku"
            else:
                # Already at haiku, can't downgrade further
                break

            pricing = MODEL_PRICING[model]
            estimated_cost = (1000 * pricing["input"] / 1_000_000 +
                             500 * pricing["output"] / 1_000_000)

        reason = f"{task_type} task with {complexity} complexity"

        return {
            "model": model,
            "reason": reason,
            "estimated_cost": estimated_cost
        }

    def create_routing_rules(self, task_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate routing rules from history.

        Args:
            task_history: [{"task_type": str, "model": str, "success": bool, "cost": float}]

        Returns:
            {"rules": [{task_type, recommended_model, confidence}]}
        """
        # Group by task_type
        by_task = {}
        for entry in task_history:
            task_type = entry.get("task_type", "unknown")
            if task_type not in by_task:
                by_task[task_type] = []
            by_task[task_type].append(entry)

        rules = []
        for task_type, entries in by_task.items():
            # Find most successful model
            model_success = {}
            for entry in entries:
                model = _get_model_type(entry.get("model", "sonnet"))
                if model not in model_success:
                    model_success[model] = {"success": 0, "total": 0}

                model_success[model]["total"] += 1
                if entry.get("success", True):
                    model_success[model]["success"] += 1

            # Best model = highest success rate
            best_model = "sonnet"
            best_rate = 0.0
            for model, stats in model_success.items():
                rate = stats["success"] / stats["total"] if stats["total"] > 0 else 0
                if rate > best_rate:
                    best_rate = rate
                    best_model = model

            rules.append({
                "task_type": task_type,
                "recommended_model": best_model,
                "confidence": best_rate
            })

        return {"rules": rules}

    def estimate_task_cost(self, task_type: str, model: str, estimated_tokens: int) -> Dict[str, Any]:
        """Estimate cost for a task.

        Args:
            task_type: task type
            model: model name
            estimated_tokens: total tokens (input + output)

        Returns:
            {"cost": float, "breakdown": {input, output}}
        """
        model_type = _get_model_type(model)
        pricing = MODEL_PRICING.get(model_type, MODEL_PRICING["sonnet"])

        # Assume 60/40 input/output split
        input_tokens = int(estimated_tokens * 0.6)
        output_tokens = int(estimated_tokens * 0.4)

        input_cost = input_tokens * pricing["input"] / 1_000_000
        output_cost = output_tokens * pricing["output"] / 1_000_000

        return {
            "cost": input_cost + output_cost,
            "breakdown": {
                "input": input_cost,
                "output": output_cost
            }
        }

    def compare_routing_strategies(self, tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compare different routing approaches.

        Args:
            tasks: [{"task_type": str, "complexity": str, "estimated_tokens": int}]

        Returns:
            {"strategies": [{name, total_cost, avg_quality}]}
        """
        strategies = []

        # Strategy 1: Always haiku
        haiku_cost = 0.0
        for task in tasks:
            tokens = task.get("estimated_tokens", 1500)
            haiku_cost += self.estimate_task_cost("", "haiku", tokens)["cost"]

        strategies.append({
            "name": "always_haiku",
            "total_cost": haiku_cost,
            "avg_quality": 0.6
        })

        # Strategy 2: Always sonnet
        sonnet_cost = 0.0
        for task in tasks:
            tokens = task.get("estimated_tokens", 1500)
            sonnet_cost += self.estimate_task_cost("", "sonnet", tokens)["cost"]

        strategies.append({
            "name": "always_sonnet",
            "total_cost": sonnet_cost,
            "avg_quality": 0.85
        })

        # Strategy 3: Smart routing
        smart_cost = 0.0
        for task in tasks:
            complexity = task.get("complexity", "medium")
            tokens = task.get("estimated_tokens", 1500)

            if complexity == "low":
                model = "haiku"
            elif complexity == "high":
                model = "opus"
            else:
                model = "sonnet"

            smart_cost += self.estimate_task_cost("", model, tokens)["cost"]

        strategies.append({
            "name": "smart_routing",
            "total_cost": smart_cost,
            "avg_quality": 0.8
        })

        return {"strategies": strategies}


class BudgetPlanner:
    """Long-term budget planning."""

    def create_weekly_budget(self, monthly_budget: float, usage_pattern: Dict[str, float]) -> Dict[str, Any]:
        """Create weekly allocation from monthly budget.

        Args:
            monthly_budget: total monthly budget
            usage_pattern: {"week1": 0.3, "week2": 0.25, "week3": 0.25, "week4": 0.2}

        Returns:
            {"weekly_allocations": {week: budget}, "total": float}
        """
        weekly_allocations = {}
        for week, proportion in usage_pattern.items():
            weekly_allocations[week] = monthly_budget * proportion

        return {
            "weekly_allocations": weekly_allocations,
            "total": sum(weekly_allocations.values())
        }

    def forecast_spending(self, current_entries: List[Dict[str, Any]], days_remaining: int) -> Dict[str, Any]:
        """Forecast spending based on current usage.

        Args:
            current_entries: usage entries so far
            days_remaining: days left in period

        Returns:
            {"projected_total": float, "daily_rate": float, "confidence": str}
        """
        total_cost = sum(e.get("cost_usd", 0) for e in current_entries)
        days_elapsed = 30 - days_remaining

        if days_elapsed == 0:
            daily_rate = 0.0
            projected_total = 0.0
        else:
            daily_rate = total_cost / days_elapsed
            projected_total = total_cost + (daily_rate * days_remaining)

        confidence = "high" if days_elapsed >= 7 else "low" if days_elapsed < 3 else "medium"

        return {
            "projected_total": projected_total,
            "daily_rate": daily_rate,
            "confidence": confidence
        }

    def recommend_adjustments(self, budget: float, current_spend: float,
                             days_elapsed: int, total_days: int) -> Dict[str, Any]:
        """Recommend mid-period budget adjustments.

        Args:
            budget: total budget for period
            current_spend: spending so far
            days_elapsed: days into period
            total_days: total days in period

        Returns:
            {"status": "on_track/over/under", "adjustment": str, "daily_target": float}
        """
        expected_spend = (budget / total_days) * days_elapsed
        variance = current_spend - expected_spend
        variance_pct = variance / expected_spend if expected_spend > 0 else 0

        days_remaining = total_days - days_elapsed
        remaining_budget = budget - current_spend
        daily_target = remaining_budget / days_remaining if days_remaining > 0 else 0

        if abs(variance_pct) < 0.1:
            status = "on_track"
            adjustment = "maintain current pace"
        elif variance_pct > 0:
            status = "over"
            adjustment = f"reduce daily spend to {daily_target:.2f}"
        else:
            status = "under"
            adjustment = f"can increase daily spend to {daily_target:.2f}"

        return {
            "status": status,
            "adjustment": adjustment,
            "daily_target": daily_target
        }

    def calculate_roi(self, entries: List[Dict[str, Any]], value_per_task: float) -> Dict[str, Any]:
        """Calculate return on investment.

        Args:
            entries: usage entries
            value_per_task: estimated value per completed task USD

        Returns:
            {"total_cost": float, "total_value": float, "roi": float, "tasks_completed": int}
        """
        total_cost = sum(e.get("cost_usd", 0) for e in entries)
        tasks_completed = len(entries)
        total_value = tasks_completed * value_per_task

        roi = (total_value - total_cost) / total_cost if total_cost > 0 else 0

        return {
            "total_cost": total_cost,
            "total_value": total_value,
            "roi": roi,
            "tasks_completed": tasks_completed
        }
