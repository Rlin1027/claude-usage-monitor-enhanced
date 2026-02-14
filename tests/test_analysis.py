"""Comprehensive tests for analysis module."""

import pytest
from claude_usage_monitor_enhanced.analysis import (
    UsagePatternAnalyzer,
    CostBreakdownAnalyzer,
    ModelMixAnalyzer,
    TokenEfficiencyAnalyzer,
    AnomalyDetector,
)


# Test fixtures
@pytest.fixture
def sample_entries():
    """Sample usage entries for testing."""
    return [
        {
            "model": "claude-3-5-sonnet",
            "input_tokens": 1000,
            "output_tokens": 500,
            "cache_creation_tokens": 200,
            "cache_read_tokens": 100,
            "cost_usd": 0.01,
            "timestamp": "2025-01-15T10:30:00Z"
        },
        {
            "model": "claude-3-5-sonnet",
            "input_tokens": 2000,
            "output_tokens": 1000,
            "cache_creation_tokens": 400,
            "cache_read_tokens": 300,
            "cost_usd": 0.025,
            "timestamp": "2025-01-15T14:00:00Z"
        },
        {
            "model": "claude-3-haiku",
            "input_tokens": 500,
            "output_tokens": 250,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 50,
            "cost_usd": 0.001,
            "timestamp": "2025-01-15T16:45:00Z"
        }
    ]


@pytest.fixture
def sample_sessions():
    """Sample session data for testing."""
    return [
        {
            "start_time": "2025-01-15T10:00:00Z",
            "end_time": "2025-01-15T10:30:00Z",
            "duration_minutes": 30,
            "total_tokens": 5000,
            "cost_usd": 0.5,
            "model": "claude-3-5-sonnet",
            "entries": [
                {
                    "input_tokens": 2000,
                    "output_tokens": 1000,
                    "cache_creation_tokens": 500,
                    "cache_read_tokens": 1500,
                    "cost_usd": 0.5
                }
            ]
        },
        {
            "start_time": "2025-01-15T14:00:00Z",
            "end_time": "2025-01-15T14:45:00Z",
            "duration_minutes": 45,
            "total_tokens": 8000,
            "cost_usd": 0.8,
            "model": "claude-3-5-sonnet",
            "entries": []
        },
        {
            "start_time": "2025-01-15T16:00:00Z",
            "end_time": "2025-01-15T16:20:00Z",
            "duration_minutes": 20,
            "total_tokens": 3000,
            "cost_usd": 0.3,
            "model": "claude-3-haiku",
            "entries": []
        }
    ]


# UsagePatternAnalyzer tests
class TestUsagePatternAnalyzer:
    def test_analyze_sessions_empty(self):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.analyze_sessions([])
        assert result["session_count"] == 0
        assert result["avg_duration_minutes"] == 0.0
        assert result["peak_hours"] == []
        assert result["model_distribution"] == {}

    def test_analyze_sessions_basic(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.analyze_sessions(sample_sessions)

        assert result["session_count"] == 3
        assert result["avg_duration_minutes"] == 31.67
        assert result["total_tokens"] == 16000
        assert len(result["peak_hours"]) <= 3
        assert "claude-3-5-sonnet" in result["model_distribution"]

    def test_analyze_sessions_model_distribution(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.analyze_sessions(sample_sessions)

        sonnet_dist = result["model_distribution"]["claude-3-5-sonnet"]
        assert sonnet_dist["count"] == 2
        assert sonnet_dist["percentage"] == pytest.approx(66.67, rel=0.1)

    def test_detect_burst_usage_empty(self):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.detect_burst_usage([], 5000)
        assert result == []

    def test_detect_burst_usage_with_bursts(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.detect_burst_usage(sample_sessions, 7000)

        assert len(result) == 1
        assert result[0]["total_tokens"] == 8000
        assert "burst_ratio" in result[0]

    def test_detect_burst_usage_sorted(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.detect_burst_usage(sample_sessions, 2000)

        # Should be sorted by token count descending
        assert result[0]["total_tokens"] >= result[-1]["total_tokens"]

    def test_calculate_session_efficiency_empty(self):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.calculate_session_efficiency({"entries": []})

        assert result["output_input_ratio"] == 0.0
        assert result["cache_hit_rate"] == 0.0
        assert result["cost_per_1k_tokens"] == 0.0

    def test_calculate_session_efficiency_with_data(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.calculate_session_efficiency(sample_sessions[0])

        assert result["output_input_ratio"] == 0.5
        assert result["cache_hit_rate"] == 0.75
        assert result["total_tokens"] == 5000

    def test_analyze_daily_distribution(self, sample_sessions):
        analyzer = UsagePatternAnalyzer()
        result = analyzer.analyze_daily_distribution(sample_sessions)

        assert len(result["hourly_buckets"]) == 24
        assert result["hourly_buckets"][10]["sessions"] == 1
        assert result["hourly_buckets"][14]["sessions"] == 1


# CostBreakdownAnalyzer tests
class TestCostBreakdownAnalyzer:
    def test_analyze_costs_empty(self):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.analyze_costs([])

        assert result["total_cost_usd"] == 0.0
        assert result["by_model"] == {}
        assert result["by_token_type"]["input"] == 0.0

    def test_analyze_costs_basic(self, sample_entries):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.analyze_costs(sample_entries)

        assert result["total_cost_usd"] == 0.036
        assert "claude-3-5-sonnet" in result["by_model"]
        assert "claude-3-haiku" in result["by_model"]

    def test_analyze_costs_percentages(self, sample_entries):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.analyze_costs(sample_entries)

        sonnet_pct = result["by_model"]["claude-3-5-sonnet"]["percentage"]
        haiku_pct = result["by_model"]["claude-3-haiku"]["percentage"]

        assert sonnet_pct + haiku_pct == pytest.approx(100.0, rel=0.1)

    def test_calculate_cost_per_task_zero_tasks(self):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.calculate_cost_per_task([{"cost_usd": 0.1}], 0)

        assert result["avg_cost_per_task"] == 0.0
        assert result["task_count"] == 0

    def test_calculate_cost_per_task_basic(self, sample_entries):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.calculate_cost_per_task(sample_entries, 10)

        assert result["task_count"] == 10
        assert result["total_cost_usd"] == 0.036
        assert result["avg_cost_per_task"] == pytest.approx(0.0036)

    def test_analyze_cache_savings(self, sample_entries):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.analyze_cache_savings(sample_entries)

        assert result["actual_cost_usd"] == 0.036
        # Cache savings can be negative if cache_creation costs more than cache_read saves
        assert "no_cache_cost_usd" in result
        assert "savings_usd" in result
        assert "savings_percentage" in result

    def test_analyze_cache_savings_no_cache(self):
        analyzer = CostBreakdownAnalyzer()
        entries = [
            {
                "model": "claude-3-5-sonnet",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0,
                "cost_usd": 0.01
            }
        ]
        result = analyzer.analyze_cache_savings(entries)

        # With no cache_read, savings should be minimal or zero
        assert result["savings_usd"] >= 0.0
        assert result["savings_percentage"] >= 0.0

    def test_project_monthly_cost_zero_days(self):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.project_monthly_cost([{"cost_usd": 0.1}], 0)

        assert result["projected_monthly_cost_usd"] == 0.0
        assert result["days_in_period"] == 0

    def test_project_monthly_cost_basic(self, sample_entries):
        analyzer = CostBreakdownAnalyzer()
        result = analyzer.project_monthly_cost(sample_entries, 7)

        assert result["days_in_period"] == 7
        assert result["period_cost_usd"] == 0.036
        daily = 0.036 / 7
        assert result["daily_avg_cost_usd"] == pytest.approx(daily, rel=0.1)
        assert result["projected_monthly_cost_usd"] == pytest.approx(daily * 30, rel=0.1)


# ModelMixAnalyzer tests
class TestModelMixAnalyzer:
    def test_analyze_model_distribution_empty(self):
        analyzer = ModelMixAnalyzer()
        result = analyzer.analyze_model_distribution([])

        assert result["total_entries"] == 0
        assert result["models"] == {}

    def test_analyze_model_distribution_basic(self, sample_entries):
        analyzer = ModelMixAnalyzer()
        result = analyzer.analyze_model_distribution(sample_entries)

        assert result["total_entries"] == 3
        assert "claude-3-5-sonnet" in result["models"]
        assert "claude-3-haiku" in result["models"]

    def test_analyze_model_distribution_percentages(self, sample_entries):
        analyzer = ModelMixAnalyzer()
        result = analyzer.analyze_model_distribution(sample_entries)

        sonnet = result["models"]["claude-3-5-sonnet"]
        assert sonnet["count"] == 2
        assert sonnet["percentage_by_count"] == pytest.approx(66.67, rel=0.1)

    def test_calculate_model_efficiency(self, sample_entries):
        analyzer = ModelMixAnalyzer()
        result = analyzer.calculate_model_efficiency(sample_entries)

        assert "claude-3-5-sonnet" in result
        assert "claude-3-haiku" in result
        assert result["claude-3-5-sonnet"]["efficiency_score"] > 0

    def test_calculate_model_efficiency_zero_cost(self):
        analyzer = ModelMixAnalyzer()
        entries = [
            {
                "model": "claude-3-5-sonnet",
                "output_tokens": 1000,
                "cost_usd": 0.0
            }
        ]
        result = analyzer.calculate_model_efficiency(entries)

        assert result["claude-3-5-sonnet"]["efficiency_score"] == 0.0

    def test_recommend_model_mix_empty(self):
        analyzer = ModelMixAnalyzer()
        result = analyzer.recommend_model_mix([], 100.0)

        assert result["budget_usd"] == 100.0
        assert result["recommendations"] == {}
        assert result["expected_output_tokens"] == 0

    def test_recommend_model_mix_basic(self, sample_entries):
        analyzer = ModelMixAnalyzer()
        result = analyzer.recommend_model_mix(sample_entries, 100.0)

        assert result["budget_usd"] == 100.0
        assert len(result["recommendations"]) > 0

        # Check percentages sum to ~100
        total_pct = sum(r["percentage"] for r in result["recommendations"].values())
        assert total_pct == pytest.approx(100.0, rel=0.1)

    def test_compare_model_costs(self):
        analyzer = ModelMixAnalyzer()
        models = ["claude-3-5-sonnet", "claude-3-haiku", "claude-3-opus"]
        result = analyzer.compare_model_costs(10000, models)

        assert result["token_count"] == 10000
        assert len(result["comparison"]) == 3

        # Opus should be most expensive
        opus_cost = result["comparison"]["claude-3-opus"]["cost_usd"]
        haiku_cost = result["comparison"]["claude-3-haiku"]["cost_usd"]
        assert opus_cost > haiku_cost

    def test_compare_model_costs_unknown_model(self):
        analyzer = ModelMixAnalyzer()
        result = analyzer.compare_model_costs(10000, ["unknown-model"])

        assert "error" in result["comparison"]["unknown-model"]


# TokenEfficiencyAnalyzer tests
class TestTokenEfficiencyAnalyzer:
    def test_analyze_token_ratios_empty(self):
        analyzer = TokenEfficiencyAnalyzer()
        result = analyzer.analyze_token_ratios([])

        assert result["input_ratio"] == 0.0
        assert result["output_ratio"] == 0.0
        assert result["total_tokens"] == 0

    def test_analyze_token_ratios_basic(self, sample_entries):
        analyzer = TokenEfficiencyAnalyzer()
        result = analyzer.analyze_token_ratios(sample_entries)

        assert result["total_tokens"] == 6300
        assert 0.0 <= result["input_ratio"] <= 1.0
        assert 0.0 <= result["output_ratio"] <= 1.0

        # Ratios should sum to 1.0
        total = (result["input_ratio"] + result["output_ratio"] +
                result["cache_creation_ratio"] + result["cache_read_ratio"])
        assert total == pytest.approx(1.0, rel=0.01)

    def test_detect_wasteful_patterns_empty(self):
        analyzer = TokenEfficiencyAnalyzer()
        result = analyzer.detect_wasteful_patterns([])

        assert result == []

    def test_detect_wasteful_patterns_high_ratio(self):
        analyzer = TokenEfficiencyAnalyzer()
        entries = [
            {
                "model": "claude-3-5-sonnet",
                "input_tokens": 10000,
                "output_tokens": 100,
                "cost_usd": 0.1
            }
        ]
        result = analyzer.detect_wasteful_patterns(entries)

        assert len(result) == 1
        assert result[0]["wasteful_score"] > 0
        assert len(result[0]["reasons"]) > 0

    def test_detect_wasteful_patterns_low_output(self):
        analyzer = TokenEfficiencyAnalyzer()
        entries = [
            {
                "model": "claude-3-5-sonnet",
                "input_tokens": 5000,
                "output_tokens": 20,
                "cost_usd": 0.05
            }
        ]
        result = analyzer.detect_wasteful_patterns(entries)

        assert len(result) == 1
        # Should flag both high ratio AND low output
        assert any("Very low output" in r for r in result[0]["reasons"])

    def test_calculate_cache_effectiveness(self, sample_entries):
        analyzer = TokenEfficiencyAnalyzer()
        result = analyzer.calculate_cache_effectiveness(sample_entries)

        assert 0.0 <= result["cache_hit_rate"] <= 1.0
        assert result["total_entries"] == 3
        assert result["entries_with_cache"] <= 3

    def test_calculate_cache_effectiveness_no_cache(self):
        analyzer = TokenEfficiencyAnalyzer()
        entries = [
            {
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0
            }
        ]
        result = analyzer.calculate_cache_effectiveness(entries)

        assert result["cache_hit_rate"] == 0.0
        assert result["entries_with_cache"] == 0

    def test_estimate_optimization_potential(self, sample_entries):
        analyzer = TokenEfficiencyAnalyzer()
        result = analyzer.estimate_optimization_potential(sample_entries)

        assert result["current_cost_usd"] == 0.036
        assert "potential_savings_usd" in result
        assert "savings_percentage" in result
        assert "recommendations" in result

    def test_estimate_optimization_potential_with_opus(self):
        analyzer = TokenEfficiencyAnalyzer()
        entries = [
            {
                "model": "claude-3-opus",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0,
                "cost_usd": 0.5
            }
        ]
        result = analyzer.estimate_optimization_potential(entries)

        # Should suggest model optimization
        assert result["recommendations"]["optimize_model_selection"] > 0


# AnomalyDetector tests
class TestAnomalyDetector:
    def test_detect_cost_anomalies_insufficient_data(self):
        detector = AnomalyDetector()
        result = detector.detect_cost_anomalies([{"cost_usd": 0.1}])

        assert result == []

    def test_detect_cost_anomalies_no_variation(self):
        detector = AnomalyDetector()
        entries = [{"cost_usd": 0.1} for _ in range(5)]
        result = detector.detect_cost_anomalies(entries)

        assert result == []

    def test_detect_cost_anomalies_with_outlier(self):
        detector = AnomalyDetector()
        entries = [
            {"cost_usd": 0.01, "model": "claude-3-haiku"},
            {"cost_usd": 0.01, "model": "claude-3-haiku"},
            {"cost_usd": 0.01, "model": "claude-3-haiku"},
            {"cost_usd": 0.015, "model": "claude-3-haiku"},
            {"cost_usd": 1.0, "model": "claude-3-opus"}  # Outlier
        ]
        result = detector.detect_cost_anomalies(entries, std_multiplier=1.5)

        assert len(result) >= 1
        assert result[0]["cost_usd"] == 1.0
        assert "z_score" in result[0]

    def test_detect_token_anomalies_insufficient_data(self):
        detector = AnomalyDetector()
        result = detector.detect_token_anomalies([{"input_tokens": 100}])

        assert result == []

    def test_detect_token_anomalies_with_outlier(self):
        detector = AnomalyDetector()
        # Need more entries with tighter variance for outlier detection
        entries = [
            {"input_tokens": 1000, "output_tokens": 500, "cache_creation_tokens": 0, "cache_read_tokens": 0},
            {"input_tokens": 1000, "output_tokens": 500, "cache_creation_tokens": 0, "cache_read_tokens": 0},
            {"input_tokens": 1000, "output_tokens": 500, "cache_creation_tokens": 0, "cache_read_tokens": 0},
            {"input_tokens": 1000, "output_tokens": 500, "cache_creation_tokens": 0, "cache_read_tokens": 0},
            {"input_tokens": 1000, "output_tokens": 500, "cache_creation_tokens": 0, "cache_read_tokens": 0},
            {"input_tokens": 200000, "output_tokens": 100000, "cache_creation_tokens": 0, "cache_read_tokens": 0}  # Massive outlier
        ]
        result = detector.detect_token_anomalies(entries)

        assert len(result) >= 1
        assert result[0]["total_tokens"] == 300000

    def test_detect_pattern_changes_insufficient_data(self):
        detector = AnomalyDetector()
        sessions = [
            {"start_time": "2025-01-15T10:00:00Z", "cost_usd": 0.1, "total_tokens": 1000}
        ]
        result = detector.detect_pattern_changes(sessions)

        assert result["change_detected"] is False
        assert "reason" in result

    def test_detect_pattern_changes_no_change(self):
        detector = AnomalyDetector()
        sessions = [
            {"start_time": "2025-01-15T10:00:00Z", "cost_usd": 0.1, "total_tokens": 1000},
            {"start_time": "2025-01-15T11:00:00Z", "cost_usd": 0.1, "total_tokens": 1000},
            {"start_time": "2025-01-15T12:00:00Z", "cost_usd": 0.1, "total_tokens": 1000},
            {"start_time": "2025-01-15T13:00:00Z", "cost_usd": 0.1, "total_tokens": 1000}
        ]
        result = detector.detect_pattern_changes(sessions)

        assert result["change_detected"] is False

    def test_detect_pattern_changes_with_change(self):
        detector = AnomalyDetector()
        sessions = [
            {"start_time": "2025-01-15T10:00:00Z", "cost_usd": 0.1, "total_tokens": 1000},
            {"start_time": "2025-01-15T11:00:00Z", "cost_usd": 0.1, "total_tokens": 1000},
            {"start_time": "2025-01-15T12:00:00Z", "cost_usd": 0.5, "total_tokens": 5000},
            {"start_time": "2025-01-15T13:00:00Z", "cost_usd": 0.5, "total_tokens": 5000}
        ]
        result = detector.detect_pattern_changes(sessions)

        assert result["change_detected"] is True
        assert result["sessions_compared"] == 4

    def test_generate_alerts_low_cost(self):
        detector = AnomalyDetector()
        entries = [
            {
                "model": "claude-3-haiku",
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0,
                "cost_usd": 0.001
            }
        ]
        result = detector.generate_alerts(entries)

        # Should have no high-cost alerts
        high_cost_alerts = [a for a in result if a["category"] == "cost"]
        assert len(high_cost_alerts) == 0

    def test_generate_alerts_high_cost(self):
        detector = AnomalyDetector()
        entries = [
            {
                "model": "claude-3-opus",
                "input_tokens": 100000,
                "output_tokens": 50000,
                "cache_creation_tokens": 0,
                "cache_read_tokens": 0,
                "cost_usd": 60.0
            }
        ]
        result = detector.generate_alerts(entries)

        # Should have high-cost alert
        high_cost_alerts = [a for a in result if a["category"] == "cost"]
        assert len(high_cost_alerts) >= 1
        assert high_cost_alerts[0]["severity"] == "high"

    def test_generate_alerts_high_opus_usage(self):
        detector = AnomalyDetector()
        entries = [
            {"model": "claude-3-opus", "input_tokens": 1000, "output_tokens": 500,
             "cache_creation_tokens": 0, "cache_read_tokens": 0, "cost_usd": 0.05},
            {"model": "claude-3-opus", "input_tokens": 1000, "output_tokens": 500,
             "cache_creation_tokens": 0, "cache_read_tokens": 0, "cost_usd": 0.05},
            {"model": "claude-3-haiku", "input_tokens": 1000, "output_tokens": 500,
             "cache_creation_tokens": 0, "cache_read_tokens": 0, "cost_usd": 0.001}
        ]
        result = detector.generate_alerts(entries)

        # Should suggest cheaper models
        optimization_alerts = [a for a in result if a["category"] == "optimization"]
        assert len(optimization_alerts) >= 1
