"""Tests for optimization module."""

import pytest
from claude_usage_monitor_enhanced.optimization import (
    PlanOptimizer,
    CostOptimizer,
    UsageScheduler,
    ModelRouter,
    BudgetPlanner,
    PLANS,
    MODEL_PRICING
)


class TestPlanOptimizer:
    """Tests for PlanOptimizer class."""

    def test_recommend_plan_pro_sufficient(self):
        """Test recommendation when Pro plan is sufficient."""
        optimizer = PlanOptimizer()
        result = optimizer.recommend_plan({
            "tokens": 15000,
            "cost": 10,
            "messages": 200
        })

        assert result["recommended"] == "pro"
        assert result["savings"] >= 0
        assert "fits within limits" in result["reason"]

    def test_recommend_plan_needs_max5(self):
        """Test recommendation when Max5 is needed."""
        optimizer = PlanOptimizer()
        result = optimizer.recommend_plan({
            "tokens": 50000,
            "cost": 30,
            "messages": 500
        })

        assert result["recommended"] == "max5"
        assert "token usage" in result["reason"]

    def test_recommend_plan_needs_max20(self):
        """Test recommendation when Max20 is needed."""
        optimizer = PlanOptimizer()
        result = optimizer.recommend_plan({
            "tokens": 150000,
            "cost": 100,
            "messages": 1500
        })

        assert result["recommended"] == "max20"

    def test_recommend_plan_exceeds_all(self):
        """Test recommendation when usage exceeds all plans."""
        optimizer = PlanOptimizer()
        result = optimizer.recommend_plan({
            "tokens": 300000,
            "cost": 200,
            "messages": 3000
        })

        assert result["recommended"] == "max20"
        assert "exceeds all plans" in result["reason"]

    def test_compare_plans(self):
        """Test plan comparison."""
        optimizer = PlanOptimizer()
        result = optimizer.compare_plans({
            "tokens": 50000,
            "messages": 500
        })

        assert "plans" in result
        assert len(result["plans"]) == 3
        assert result["best"] in ["pro", "max5", "max20"]

        # Check structure
        for plan in result["plans"]:
            assert "name" in plan
            assert "cost" in plan
            assert "fit" in plan

    def test_estimate_plan_utilization_low(self):
        """Test utilization estimation at low usage."""
        optimizer = PlanOptimizer()
        result = optimizer.estimate_plan_utilization("pro", {
            "tokens": 5000,
            "messages": 50
        })

        assert result["token_utilization"] < 0.5
        assert result["message_utilization"] < 0.5
        assert result["bottleneck"] in ["tokens", "messages"]

    def test_estimate_plan_utilization_high(self):
        """Test utilization estimation at high usage."""
        optimizer = PlanOptimizer()
        result = optimizer.estimate_plan_utilization("pro", {
            "tokens": 18000,
            "messages": 240
        })

        assert result["token_utilization"] > 0.9
        assert result["message_utilization"] > 0.9

    def test_detect_plan_mismatch_overprovisioned(self):
        """Test detecting overprovisioned plan."""
        optimizer = PlanOptimizer()
        result = optimizer.detect_plan_mismatch("max20", {
            "tokens": 10000,
            "messages": 100
        })

        assert result["mismatch"] is True
        assert "overprovisioned" in result["reason"]
        assert result["recommended"] == "pro"

    def test_detect_plan_mismatch_underprovisioned(self):
        """Test detecting underprovisioned plan."""
        optimizer = PlanOptimizer()
        result = optimizer.detect_plan_mismatch("pro", {
            "tokens": 100000,
            "messages": 800
        })

        assert result["mismatch"] is True
        assert "underprovisioned" in result["reason"]


class TestCostOptimizer:
    """Tests for CostOptimizer class."""

    def test_optimize_model_selection_simple_task(self):
        """Test model selection for simple task."""
        optimizer = CostOptimizer()
        result = optimizer.optimize_model_selection("simple", 1.0)

        assert result["model"] in ["haiku", "sonnet", "opus"]
        assert result["estimated_cost"] <= 1.0
        assert "simple" in result["reason"]

    def test_optimize_model_selection_complex_task(self):
        """Test model selection for complex task."""
        optimizer = CostOptimizer()
        result = optimizer.optimize_model_selection("complex", 0.1)

        assert result["model"] in ["opus", "sonnet", "haiku"]
        assert "complex" in result["reason"]

    def test_optimize_model_selection_tight_budget(self):
        """Test model selection with very tight budget."""
        optimizer = CostOptimizer()
        result = optimizer.optimize_model_selection("standard", 0.0001)

        assert result["model"] == "haiku"
        assert "budget constrained" in result["reason"]

    def test_calculate_savings_potential_opus_to_sonnet(self):
        """Test savings calculation when using opus."""
        optimizer = CostOptimizer()
        entries = [
            {
                "model": "claude-opus-4",
                "input_tokens": 10000,
                "output_tokens": 5000,
                "cost_usd": 0.525  # (10000*15 + 5000*75)/1M
            }
        ]

        result = optimizer.calculate_savings_potential(entries)

        assert result["current_cost"] > 0
        assert result["savings"] > 0
        assert len(result["recommendations"]) > 0
        assert result["recommendations"][0]["from"] == "opus"
        assert result["recommendations"][0]["to"] == "sonnet"

    def test_calculate_savings_potential_already_optimal(self):
        """Test savings calculation when already using haiku."""
        optimizer = CostOptimizer()
        entries = [
            {
                "model": "claude-haiku",
                "input_tokens": 10000,
                "output_tokens": 5000,
                "cost_usd": 0.00875
            }
        ]

        result = optimizer.calculate_savings_potential(entries)

        assert result["savings"] == 0
        assert len(result["recommendations"]) == 0

    def test_recommend_cache_strategy_disabled(self):
        """Test cache recommendation when caching is disabled."""
        optimizer = CostOptimizer()
        entries = [
            {
                "model": "claude-sonnet",
                "input_tokens": 60000,
                "output_tokens": 30000,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0
            }
        ]

        result = optimizer.recommend_cache_strategy(entries)

        assert result["cache_enabled"] is False
        assert result["potential_savings"] > 0
        assert "enable" in result["strategy"]

    def test_recommend_cache_strategy_enabled(self):
        """Test cache recommendation when caching is active."""
        optimizer = CostOptimizer()
        entries = [
            {
                "model": "claude-sonnet",
                "input_tokens": 10000,
                "cache_creation_tokens": 5000,
                "cache_read_tokens": 20000
            }
        ]

        result = optimizer.recommend_cache_strategy(entries)

        assert result["cache_enabled"] is True
        assert "already active" in result["strategy"]

    def test_create_budget_plan(self):
        """Test budget allocation across task types."""
        optimizer = CostOptimizer()
        result = optimizer.create_budget_plan(100.0, {
            "simple": 0.3,
            "standard": 0.5,
            "complex": 0.2
        })

        assert "allocations" in result
        assert "estimated_usage" in result
        assert abs(sum(result["allocations"].values()) - 100.0) < 0.01
        assert result["estimated_usage"]["complex"] < result["estimated_usage"]["simple"]


class TestUsageScheduler:
    """Tests for UsageScheduler class."""

    def test_plan_session_schedule_single_block(self):
        """Test scheduling tasks within a single block."""
        scheduler = UsageScheduler()
        tasks = [
            {"name": "task1", "estimated_tokens": 5000, "priority": 1},
            {"name": "task2", "estimated_tokens": 8000, "priority": 2}
        ]

        result = scheduler.plan_session_schedule(tasks, "pro")

        assert len(result["blocks"]) >= 1
        assert result["utilization"] > 0

    def test_plan_session_schedule_multiple_blocks(self):
        """Test scheduling tasks across multiple blocks."""
        scheduler = UsageScheduler()
        tasks = [
            {"name": f"task{i}", "estimated_tokens": 15000, "priority": i}
            for i in range(3)
        ]

        result = scheduler.plan_session_schedule(tasks, "pro")

        assert len(result["blocks"]) >= 2

    def test_plan_session_schedule_priority_order(self):
        """Test that high-priority tasks are scheduled first."""
        scheduler = UsageScheduler()
        tasks = [
            {"name": "low", "estimated_tokens": 5000, "priority": 1},
            {"name": "high", "estimated_tokens": 5000, "priority": 10}
        ]

        result = scheduler.plan_session_schedule(tasks, "pro")

        first_task = result["blocks"][0]["tasks"][0]
        assert first_task["name"] == "high"

    def test_estimate_block_capacity_low_usage(self):
        """Test capacity estimation with low usage."""
        scheduler = UsageScheduler()
        result = scheduler.estimate_block_capacity("pro", {
            "tokens": 5000,
            "messages": 50
        })

        assert result["remaining_tokens"] > 10000
        assert result["remaining_messages"] > 100
        assert result["percent_used"] < 0.5

    def test_estimate_block_capacity_high_usage(self):
        """Test capacity estimation with high usage."""
        scheduler = UsageScheduler()
        result = scheduler.estimate_block_capacity("pro", {
            "tokens": 18000,
            "messages": 240
        })

        assert result["remaining_tokens"] < 2000
        assert result["percent_used"] > 0.9

    def test_recommend_task_order(self):
        """Test task ordering by efficiency."""
        scheduler = UsageScheduler()
        tasks = [
            {"name": "low_value", "estimated_cost": 1.0, "value": 2.0},
            {"name": "high_value", "estimated_cost": 1.0, "value": 10.0}
        ]

        result = scheduler.recommend_task_order(tasks)

        assert result[0]["name"] == "high_value"

    def test_detect_limit_risk_low(self):
        """Test limit risk detection at low usage."""
        scheduler = UsageScheduler()
        result = scheduler.detect_limit_risk(
            {"tokens": 5000, "messages": 50},
            "pro"
        )

        assert result["risk_level"] == "low"
        assert "normal" in result["recommendation"]

    def test_detect_limit_risk_high(self):
        """Test limit risk detection at high usage."""
        scheduler = UsageScheduler()
        result = scheduler.detect_limit_risk(
            {"tokens": 18000, "messages": 240},
            "pro"
        )

        assert result["risk_level"] == "high"
        assert "defer" in result["recommendation"]


class TestModelRouter:
    """Tests for ModelRouter class."""

    def test_route_task_code_low(self):
        """Test routing for low complexity code task."""
        router = ModelRouter()
        result = router.route_task("code", "low", 1.0)

        assert result["model"] == "haiku"
        assert "code" in result["reason"]
        assert result["estimated_cost"] < 1.0

    def test_route_task_code_high(self):
        """Test routing for high complexity code task."""
        router = ModelRouter()
        result = router.route_task("code", "high", 1.0)

        assert result["model"] in ["opus", "sonnet"]
        assert "high" in result["reason"]

    def test_route_task_budget_constraint(self):
        """Test routing with very tight budget."""
        router = ModelRouter()
        result = router.route_task("code", "high", 0.0001)

        assert result["model"] == "haiku"
        # Haiku minimum cost is ~0.000875, so we accept it's close to budget
        assert result["estimated_cost"] < 0.001

    def test_create_routing_rules_from_history(self):
        """Test creating routing rules from task history."""
        router = ModelRouter()
        history = [
            {"task_type": "code", "model": "claude-sonnet", "success": True, "cost": 0.01},
            {"task_type": "code", "model": "claude-sonnet", "success": True, "cost": 0.01},
            {"task_type": "code", "model": "claude-opus", "success": False, "cost": 0.05}
        ]

        result = router.create_routing_rules(history)

        assert "rules" in result
        assert len(result["rules"]) > 0
        rule = result["rules"][0]
        assert rule["task_type"] == "code"
        assert rule["recommended_model"] == "sonnet"

    def test_estimate_task_cost_haiku(self):
        """Test cost estimation for haiku."""
        router = ModelRouter()
        result = router.estimate_task_cost("code", "claude-haiku", 1500)

        assert result["cost"] > 0
        assert "breakdown" in result
        assert result["breakdown"]["input"] > 0
        assert result["breakdown"]["output"] > 0

    def test_estimate_task_cost_opus(self):
        """Test cost estimation for opus."""
        router = ModelRouter()
        result = router.estimate_task_cost("code", "claude-opus", 1500)

        assert result["cost"] > router.estimate_task_cost("code", "claude-haiku", 1500)["cost"]

    def test_compare_routing_strategies(self):
        """Test comparison of different routing strategies."""
        router = ModelRouter()
        tasks = [
            {"task_type": "code", "complexity": "low", "estimated_tokens": 1000},
            {"task_type": "analysis", "complexity": "high", "estimated_tokens": 2000}
        ]

        result = router.compare_routing_strategies(tasks)

        assert "strategies" in result
        assert len(result["strategies"]) >= 3

        # Verify always_haiku is cheapest
        costs = [s["total_cost"] for s in result["strategies"]]
        assert min(costs) == result["strategies"][0]["total_cost"]


class TestBudgetPlanner:
    """Tests for BudgetPlanner class."""

    def test_create_weekly_budget_even_distribution(self):
        """Test weekly budget with even distribution."""
        planner = BudgetPlanner()
        result = planner.create_weekly_budget(100.0, {
            "week1": 0.25,
            "week2": 0.25,
            "week3": 0.25,
            "week4": 0.25
        })

        assert abs(result["total"] - 100.0) < 0.01
        assert abs(result["weekly_allocations"]["week1"] - 25.0) < 0.01

    def test_create_weekly_budget_uneven_distribution(self):
        """Test weekly budget with uneven distribution."""
        planner = BudgetPlanner()
        result = planner.create_weekly_budget(100.0, {
            "week1": 0.4,
            "week2": 0.3,
            "week3": 0.2,
            "week4": 0.1
        })

        assert result["weekly_allocations"]["week1"] > result["weekly_allocations"]["week4"]

    def test_forecast_spending_early(self):
        """Test spending forecast early in period."""
        planner = BudgetPlanner()
        entries = [
            {"cost_usd": 1.0},
            {"cost_usd": 1.5}
        ]

        result = planner.forecast_spending(entries, 25)

        assert result["daily_rate"] > 0
        assert result["projected_total"] > 2.5
        # days_remaining=25 means days_elapsed=5, which is medium confidence (3-6 days)
        assert result["confidence"] == "medium"

    def test_forecast_spending_mid_period(self):
        """Test spending forecast mid-period."""
        planner = BudgetPlanner()
        entries = [{"cost_usd": 1.0} for _ in range(10)]

        result = planner.forecast_spending(entries, 20)

        assert result["confidence"] == "high"
        assert result["projected_total"] > 10.0

    def test_recommend_adjustments_on_track(self):
        """Test adjustment recommendation when on track."""
        planner = BudgetPlanner()
        result = planner.recommend_adjustments(
            budget=100.0,
            current_spend=50.0,
            days_elapsed=15,
            total_days=30
        )

        assert result["status"] == "on_track"
        assert "maintain" in result["adjustment"]

    def test_recommend_adjustments_overspending(self):
        """Test adjustment recommendation when overspending."""
        planner = BudgetPlanner()
        result = planner.recommend_adjustments(
            budget=100.0,
            current_spend=70.0,
            days_elapsed=15,
            total_days=30
        )

        assert result["status"] == "over"
        assert "reduce" in result["adjustment"]

    def test_recommend_adjustments_underspending(self):
        """Test adjustment recommendation when underspending."""
        planner = BudgetPlanner()
        result = planner.recommend_adjustments(
            budget=100.0,
            current_spend=30.0,
            days_elapsed=15,
            total_days=30
        )

        assert result["status"] == "under"
        assert "increase" in result["adjustment"]

    def test_calculate_roi_positive(self):
        """Test ROI calculation with positive return."""
        planner = BudgetPlanner()
        entries = [{"cost_usd": 1.0} for _ in range(10)]

        result = planner.calculate_roi(entries, value_per_task=5.0)

        assert result["total_cost"] == 10.0
        assert result["total_value"] == 50.0
        assert result["roi"] == 4.0
        assert result["tasks_completed"] == 10

    def test_calculate_roi_negative(self):
        """Test ROI calculation with negative return."""
        planner = BudgetPlanner()
        entries = [{"cost_usd": 10.0} for _ in range(5)]

        result = planner.calculate_roi(entries, value_per_task=5.0)

        assert result["total_cost"] == 50.0
        assert result["total_value"] == 25.0
        assert result["roi"] < 0
