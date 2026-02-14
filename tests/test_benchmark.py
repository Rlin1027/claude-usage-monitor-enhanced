"""
Comprehensive test suite for benchmark module.

Tests all 5 benchmark classes with 40 total tests.
"""

import pytest
from claude_usage_monitor_enhanced.benchmark import (
    BurnRateBenchmark,
    PlanUtilizationBenchmark,
    CostPerformanceBenchmark,
    ForecastBenchmark,
    BenchmarkReporter,
    PLANS,
)


# BurnRateBenchmark tests (8 tests)

def test_calculate_burn_rate_normal():
    result = BurnRateBenchmark.calculate_burn_rate(10000, 30)
    assert result["tokens_per_min"] == 333.33
    assert result["cost_per_hour"] > 0


def test_calculate_burn_rate_zero_duration():
    result = BurnRateBenchmark.calculate_burn_rate(10000, 0)
    assert result["tokens_per_min"] == 0.0
    assert result["cost_per_hour"] == 0.0


def test_compare_burn_rates_empty():
    result = BurnRateBenchmark.compare_burn_rates([])
    assert result["ranked"] == []
    assert result["avg_tokens_per_min"] == 0.0


def test_compare_burn_rates_multiple():
    sessions = [
        {"total_tokens": 6000, "duration_minutes": 30},
        {"total_tokens": 12000, "duration_minutes": 30},
        {"total_tokens": 3000, "duration_minutes": 30},
    ]
    result = BurnRateBenchmark.compare_burn_rates(sessions)
    assert len(result["ranked"]) == 3
    assert result["ranked"][0]["tokens_per_min"] == 400.0
    assert result["avg_tokens_per_min"] == 233.33


def test_estimate_time_to_limit_tokens():
    burn_rate = {"tokens_per_min": 10000, "cost_per_hour": 1.8}
    current_usage = {"tokens_used": 5_000_000, "cost_used": 5.0, "messages_used": 50}
    result = BurnRateBenchmark.estimate_time_to_limit(burn_rate, "pro", current_usage)
    assert "tokens_limit_minutes" in result
    assert result["tokens_limit_minutes"] == 1400.0


def test_estimate_time_to_limit_zero_burn():
    burn_rate = {"tokens_per_min": 0, "cost_per_hour": 0}
    current_usage = {"tokens_used": 1_000_000, "cost_used": 1.0, "messages_used": 10}
    result = BurnRateBenchmark.estimate_time_to_limit(burn_rate, "pro", current_usage)
    assert result["tokens_limit_minutes"] == float("inf")


def test_analyze_burn_rate_trend_insufficient_data():
    result = BurnRateBenchmark.analyze_burn_rate_trend([])
    assert result["trend"] == "insufficient_data"


def test_analyze_burn_rate_trend_increasing():
    sessions = [
        {"total_tokens": 3000, "duration_minutes": 30},
        {"total_tokens": 4000, "duration_minutes": 30},
        {"total_tokens": 6000, "duration_minutes": 30},
        {"total_tokens": 8000, "duration_minutes": 30},
    ]
    result = BurnRateBenchmark.analyze_burn_rate_trend(sessions)
    assert result["trend"] == "increasing"
    assert result["direction"] > 0


# PlanUtilizationBenchmark tests (8 tests)

def test_score_utilization_pro_low():
    usage = {"tokens_used": 1_000_000, "cost_used": 1.0, "messages_used": 25}
    result = PlanUtilizationBenchmark.score_utilization("pro", usage)
    assert result["token_utilization"] == 5.26
    assert result["overall"] < 15


def test_score_utilization_pro_high():
    usage = {"tokens_used": 18_000_000, "cost_used": 17.0, "messages_used": 240}
    result = PlanUtilizationBenchmark.score_utilization("pro", usage)
    assert result["token_utilization"] > 90
    assert result["overall"] > 90


def test_score_utilization_max5():
    usage = {"tokens_used": 44_000_000, "cost_used": 17.5, "messages_used": 500}
    result = PlanUtilizationBenchmark.score_utilization("max5", usage)
    assert result["token_utilization"] == 50.0
    assert result["overall"] == 50.0


def test_compare_plan_efficiency_empty():
    result = PlanUtilizationBenchmark.compare_plan_efficiency("pro", [])
    assert result["trend"] == "no_data"


def test_compare_plan_efficiency_improving():
    history = [
        {"tokens_used": 5_000_000, "cost_used": 5.0, "messages_used": 50},
        {"tokens_used": 10_000_000, "cost_used": 10.0, "messages_used": 100},
        {"tokens_used": 15_000_000, "cost_used": 15.0, "messages_used": 150},
    ]
    result = PlanUtilizationBenchmark.compare_plan_efficiency("pro", history)
    assert result["trend"] == "improving"
    assert len(result["efficiency_scores"]) == 3


def test_detect_underutilization_true():
    usage = {"tokens_used": 2_000_000, "cost_used": 2.0, "messages_used": 20}
    result = PlanUtilizationBenchmark.detect_underutilization("pro", usage)
    assert result["underutilized"] is True
    assert result["wasted_capacity"]["tokens"] > 0


def test_detect_underutilization_false():
    usage = {"tokens_used": 15_000_000, "cost_used": 15.0, "messages_used": 200}
    result = PlanUtilizationBenchmark.detect_underutilization("pro", usage)
    assert result["underutilized"] is False


def test_benchmark_against_ideal_optimal():
    usage = {"tokens_used": 16_000_000, "cost_used": 15.0, "messages_used": 210}
    result = PlanUtilizationBenchmark.benchmark_against_ideal("pro", usage)
    assert result["status"] == "optimal"
    assert abs(result["gap"]) < 10


# CostPerformanceBenchmark tests (8 tests)

def test_calculate_cost_per_token_single_model():
    entries = [
        {"model": "claude-3-5-sonnet", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01},
        {"model": "claude-3-5-sonnet", "input_tokens": 2000, "output_tokens": 1000, "cost_usd": 0.02},
    ]
    result = CostPerformanceBenchmark.calculate_cost_per_token(entries)
    assert "claude-3-5-sonnet" in result
    assert result["claude-3-5-sonnet"] > 0


def test_calculate_cost_per_token_multiple_models():
    entries = [
        {"model": "claude-opus-4-6", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.05},
        {"model": "claude-haiku-4", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.002},
    ]
    result = CostPerformanceBenchmark.calculate_cost_per_token(entries)
    assert len(result) == 2
    assert result["claude-opus-4-6"] > result["claude-haiku-4"]


def test_benchmark_model_value_single_model():
    entries = [
        {"model": "claude-3-5-sonnet", "output_tokens": 5000, "cost_usd": 0.1},
        {"model": "claude-3-5-sonnet", "output_tokens": 10000, "cost_usd": 0.2},
    ]
    result = CostPerformanceBenchmark.benchmark_model_value(entries)
    assert "claude-3-5-sonnet" in result
    assert result["claude-3-5-sonnet"] == 50000.0


def test_benchmark_model_value_zero_cost():
    entries = [
        {"model": "test-model", "output_tokens": 1000, "cost_usd": 0.0},
    ]
    result = CostPerformanceBenchmark.benchmark_model_value(entries)
    assert "test-model" not in result


def test_compare_cost_efficiency_improvement():
    period1 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.02},
        {"input_tokens": 2000, "output_tokens": 1000, "cost_usd": 0.04},
    ]
    period2 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01},
        {"input_tokens": 2000, "output_tokens": 1000, "cost_usd": 0.02},
    ]
    result = CostPerformanceBenchmark.compare_cost_efficiency(period1, period2)
    assert result["improvement_pct"] == 100.0


def test_compare_cost_efficiency_no_change():
    period1 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01},
    ]
    period2 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01},
    ]
    result = CostPerformanceBenchmark.compare_cost_efficiency(period1, period2)
    assert result["improvement_pct"] == 0.0


def test_calculate_cache_roi_positive():
    entries = [
        {"cache_creation_tokens": 10000, "cache_read_tokens": 100000, "cost_usd": 0.1},
        {"cache_creation_tokens": 5000, "cache_read_tokens": 50000, "cost_usd": 0.05},
    ]
    result = CostPerformanceBenchmark.calculate_cache_roi(entries)
    assert result["roi_pct"] > 0
    assert result["savings"] > 0


def test_calculate_cache_roi_zero_cache():
    entries = [
        {"cache_creation_tokens": 0, "cache_read_tokens": 0, "cost_usd": 0.01},
    ]
    result = CostPerformanceBenchmark.calculate_cache_roi(entries)
    assert result["cache_creation_cost"] == 0.0
    assert result["roi_pct"] == 0


# ForecastBenchmark tests (8 tests)

def test_forecast_daily_usage_empty():
    result = ForecastBenchmark.forecast_daily_usage([], 7)
    assert result["forecast"] == []


def test_forecast_daily_usage_multiple_days():
    history = [
        {"total_tokens": 1000, "cost_usd": 0.01},
        {"total_tokens": 2000, "cost_usd": 0.02},
        {"total_tokens": 1500, "cost_usd": 0.015},
    ]
    result = ForecastBenchmark.forecast_daily_usage(history, 7)
    assert len(result["forecast"]) == 7
    assert result["forecast"][0]["day"] == 1
    assert result["avg_daily_tokens"] == 1500.0


def test_forecast_monthly_cost_empty():
    result = ForecastBenchmark.forecast_monthly_cost([])
    assert result["monthly_cost"] == 0.0


def test_forecast_monthly_cost_normal():
    history = [
        {"cost_usd": 0.5},
        {"cost_usd": 0.6},
        {"cost_usd": 0.4},
    ]
    result = ForecastBenchmark.forecast_monthly_cost(history)
    assert result["avg_daily_cost"] == 0.5
    assert result["projected_monthly_cost"] == 15.0


def test_calculate_forecast_accuracy_perfect():
    forecast = {"projected_tokens": 10000}
    actual = {"total_tokens": 10000}
    result = ForecastBenchmark.calculate_forecast_accuracy(forecast, actual)
    assert result["accuracy"] == 100.0
    assert result["error_pct"] == 0.0


def test_calculate_forecast_accuracy_off():
    forecast = {"projected_tokens": 10000}
    actual = {"total_tokens": 8000}
    result = ForecastBenchmark.calculate_forecast_accuracy(forecast, actual)
    assert result["accuracy"] == 75.0
    assert result["error_pct"] == 25.0


def test_generate_usage_scenarios_empty():
    result = ForecastBenchmark.generate_usage_scenarios([])
    assert result["best"] == {}
    assert result["average"] == {}
    assert result["worst"] == {}


def test_generate_usage_scenarios_normal():
    history = [
        {"total_tokens": 5000, "cost_usd": 0.05},
        {"total_tokens": 6000, "cost_usd": 0.06},
        {"total_tokens": 7000, "cost_usd": 0.07},
        {"total_tokens": 8000, "cost_usd": 0.08},
    ]
    result = ForecastBenchmark.generate_usage_scenarios(history)
    assert result["average"]["daily_tokens"] == 6500.0
    assert result["worst"]["daily_tokens"] > result["average"]["daily_tokens"]
    assert result["best"]["daily_tokens"] < result["average"]["daily_tokens"]


# BenchmarkReporter tests (8 tests)

def test_run_full_benchmark_basic():
    entries = [
        {"model": "claude-3-5-sonnet", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01,
         "cache_creation_tokens": 100, "cache_read_tokens": 200},
        {"model": "claude-3-5-sonnet", "input_tokens": 2000, "output_tokens": 1000, "cost_usd": 0.02,
         "cache_creation_tokens": 200, "cache_read_tokens": 400},
    ]
    result = BenchmarkReporter.run_full_benchmark(entries, "pro")
    assert result["plan"] == "pro"
    assert result["total_usage"]["tokens_used"] == 4500
    assert result["total_usage"]["messages_used"] == 2


def test_run_full_benchmark_empty():
    result = BenchmarkReporter.run_full_benchmark([], "pro")
    assert result["total_usage"]["tokens_used"] == 0
    assert result["total_usage"]["cost_used"] == 0


def test_generate_report_structure():
    benchmark_result = {
        "plan": "pro",
        "total_usage": {"tokens_used": 10000, "cost_used": 1.5, "messages_used": 50},
        "utilization": {"token_utilization": 50.0, "cost_utilization": 8.33, "message_utilization": 20.0, "overall": 26.11},
        "cache_roi": {"roi_pct": 150.0, "savings": 0.05},
        "cost_per_token": {},
        "model_value": {}
    }
    report = BenchmarkReporter.generate_report(benchmark_result)
    assert "CLAUDE USAGE BENCHMARK REPORT" in report
    assert "Plan: PRO" in report
    assert "Total Tokens: 10,000" in report


def test_generate_report_formatting():
    benchmark_result = {
        "plan": "max5",
        "total_usage": {"tokens_used": 50_000_000, "cost_used": 20.0, "messages_used": 500},
        "utilization": {"token_utilization": 56.82, "cost_utilization": 57.14, "message_utilization": 50.0, "overall": 54.65},
        "cache_roi": {"roi_pct": 75.0, "savings": 1.25},
        "cost_per_token": {},
        "model_value": {}
    }
    report = BenchmarkReporter.generate_report(benchmark_result)
    assert "50,000,000" in report
    assert "$20.0000" in report


def test_compare_periods_basic():
    period1 = [
        {"model": "claude-3-5-sonnet", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.02,
         "cache_creation_tokens": 50, "cache_read_tokens": 100},
    ]
    period2 = [
        {"model": "claude-3-5-sonnet", "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01,
         "cache_creation_tokens": 50, "cache_read_tokens": 100},
    ]
    result = BenchmarkReporter.compare_periods(period1, period2, "pro")
    assert "period1" in result
    assert "period2" in result
    assert "efficiency_comparison" in result


def test_compare_periods_improvement():
    period1 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.03, "cache_creation_tokens": 0, "cache_read_tokens": 0},
    ]
    period2 = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.015, "cache_creation_tokens": 0, "cache_read_tokens": 0},
    ]
    result = BenchmarkReporter.compare_periods(period1, period2, "pro")
    assert result["efficiency_comparison"]["improvement_pct"] == 100.0


def test_generate_recommendations_underutilized():
    benchmark_result = {
        "utilization": {"overall": 30.0},
        "cache_roi": {"roi_pct": 100.0}
    }
    recommendations = BenchmarkReporter.generate_recommendations(benchmark_result)
    assert len(recommendations) >= 1
    assert recommendations[0]["type"] == "underutilization"
    assert recommendations[0]["priority"] == "high"


def test_generate_recommendations_overutilized():
    benchmark_result = {
        "utilization": {"overall": 95.0},
        "cache_roi": {"roi_pct": -10.0}
    }
    recommendations = BenchmarkReporter.generate_recommendations(benchmark_result)
    assert len(recommendations) == 2
    types = [r["type"] for r in recommendations]
    assert "overutilization" in types
    assert "cache_warning" in types
