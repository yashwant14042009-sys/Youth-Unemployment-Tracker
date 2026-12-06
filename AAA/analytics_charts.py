"""Matplotlib analytics & chart generation from CSV datasets."""

from __future__ import annotations

import base64
import csv
import io
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#e2e4f0",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": "#eef0fb",
    "grid.linestyle": "--",
    "grid.alpha": 0.9,
})


def _read_csv(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def generate_student_analytics(role_filter: str = "") -> dict[str, Any]:
    """Generate Student Unemployment Analytics: Histogram, Line Plot, and Histogram."""
    cand_rows = _read_csv("candidates_dataset.csv")
    trend_rows = _read_csv("youth_unemployment_trends.csv")

    if role_filter:
        filtered = [r for r in cand_rows if r["target_role"] == role_filter]
        if not filtered:
            filtered = cand_rows
    else:
        filtered = cand_rows

    scores = np.array([float(r["readiness_score"]) for r in filtered], dtype=float)
    weeks = np.array([float(r["time_to_placement_weeks"]) for r in filtered], dtype=float)

    # 1. HISTOGRAM: Job Readiness Score Distribution
    fig1, ax1 = plt.subplots(figsize=(6.0, 3.6))
    ax1.hist(scores, bins=10, color="#5c5ff3", edgecolor="#ffffff", alpha=0.88)
    ax1.axvline(scores.mean(), color="#ec4899", linestyle="--", linewidth=2, label=f"Mean: {scores.mean():.1f}")
    ax1.axvline(66.0, color="#22c55e", linestyle=":", linewidth=2, label="Placement Threshold (66)")
    ax1.set_title("Histogram: Youth Job Readiness Score Distribution", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax1.set_xlabel("Readiness Score (0–100)")
    ax1.set_ylabel("Number of Youth Candidates")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8.5)
    hist_readiness_b64 = _fig_to_base64(fig1)

    # 2. LINE PLOT: Youth Unemployment Rate vs AI Placement Rate over Time
    fig2, ax2 = plt.subplots(figsize=(6.4, 3.6))
    x = [r["period"] for r in trend_rows]
    unemp = [float(r["youth_unemployment_rate"]) for r in trend_rows]
    mismatch = [float(r["skill_mismatch_index"]) for r in trend_rows]
    ai_place = [float(r["ai_assisted_placement_rate"]) for r in trend_rows]

    ax2.plot(x, unemp, marker="o", linewidth=2.4, color="#ef4444", label="Youth Unemployment Rate (%)")
    ax2.plot(x, mismatch, marker="s", linewidth=2.2, color="#f59e0b", label="Skill Mismatch Index")
    ax2.plot(x, ai_place, marker="^", linewidth=2.4, color="#22c55e", label="AI-Assisted Placement Rate (%)")
    ax2.set_title("Line Plot: Youth Unemployment & AI Placement Trend (2021–2026)", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax2.set_xlabel("Period")
    ax2.set_ylabel("Percentage / Index")
    ax2.tick_params(axis="x", rotation=35, labelsize=8)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8)
    line_trend_b64 = _fig_to_base64(fig2)

    # 3. HISTOGRAM: Time-to-Placement Distribution (Weeks)
    fig3, ax3 = plt.subplots(figsize=(6.0, 3.6))
    ax3.hist(weeks, bins=9, color="#7c5ff5", edgecolor="#ffffff", alpha=0.88)
    ax3.axvline(weeks.mean(), color="#f59e0b", linestyle="--", linewidth=2, label=f"Avg: {weeks.mean():.1f} wks")
    ax3.set_title("Histogram: Job Search Duration (Time-to-Placement)", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax3.set_xlabel("Weeks to Get Placed")
    ax3.set_ylabel("Number of Candidates")
    ax3.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8.5)
    hist_weeks_b64 = _fig_to_base64(fig3)

    latest = trend_rows[-1]
    return {
        "kpis": {
            "current_youth_unemployment": float(latest["youth_unemployment_rate"]),
            "skill_mismatch_index": float(latest["skill_mismatch_index"]),
            "ai_placement_rate": float(latest["ai_assisted_placement_rate"]),
            "avg_readiness_score": round(float(scores.mean()), 1),
            "avg_placement_weeks": round(float(weeks.mean()), 1),
            "sample_size": int(len(filtered)),
        },
        "charts": {
            "readiness_histogram": hist_readiness_b64,
            "unemployment_line_plot": line_trend_b64,
            "placement_weeks_histogram": hist_weeks_b64,
        },
    }


def generate_employer_market_analytics() -> dict[str, Any]:
    """Generate Employer Market Analytics: Skill Demand vs Supply, Demand Line Plot & Readiness Histogram."""
    cand_rows = _read_csv("candidates_dataset.csv")
    job_rows = _read_csv("jobs_dataset.csv")
    trend_rows = _read_csv("youth_unemployment_trends.csv")

    demand_counter: Counter[str] = Counter()
    for r in job_rows:
        for sk in r["required_skills"].split("|"):
            if sk.strip():
                demand_counter[sk.strip()] += 1

    supply_counter: Counter[str] = Counter()
    for r in cand_rows:
        for sk in r["skills"].split("|"):
            if sk.strip():
                supply_counter[sk.strip()] += 1

    top_skills = [k for k, _ in demand_counter.most_common(8)]
    demand_vals = [demand_counter[k] * 10 for k in top_skills]
    supply_vals = [round(supply_counter[k] / max(len(cand_rows), 1) * 100, 1) for k in top_skills]

    # 1. Skill Demand vs Supply Gap Chart
    fig1, ax1 = plt.subplots(figsize=(6.4, 3.8))
    idx = range(len(top_skills))
    w = 0.36
    ax1.bar([i - w / 2 for i in idx], demand_vals, width=w, color="#5c5ff3", label="Market Demand Score")
    ax1.bar([i + w / 2 for i in idx], supply_vals, width=w, color="#22c55e", label="Candidate Supply (%)")
    ax1.set_xticks(list(idx))
    ax1.set_xticklabels(top_skills, rotation=28, ha="right", fontsize=8.5)
    ax1.set_title("Market Analytics: Skill Demand vs Candidate Supply", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax1.set_ylabel("Score / Percentage")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8.5)
    skill_gap_b64 = _fig_to_base64(fig1)

    # 2. Line Plot: Active Openings & Avg Job Search Duration
    fig2, ax2 = plt.subplots(figsize=(6.4, 3.6))
    x = [r["period"] for r in trend_rows]
    openings_k = [float(r["active_openings"]) / 1000.0 for r in trend_rows]
    search_wks = [float(r["avg_job_search_weeks"]) for r in trend_rows]
    ax2.plot(x, openings_k, marker="o", linewidth=2.4, color="#5c5ff3", label="Active Tech Openings (k)")
    ax2.plot(x, search_wks, marker="s", linewidth=2.2, color="#ec4899", label="Avg Hiring Cycle (Weeks)")
    ax2.set_title("Line Plot: Hiring Volume vs Time-to-Hire Trend", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax2.tick_params(axis="x", rotation=35, labelsize=8)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8.5)
    hiring_line_b64 = _fig_to_base64(fig2)

    # 3. Histogram: Talent Pool Readiness Score Distribution
    scores = np.array([float(r["readiness_score"]) for r in cand_rows], dtype=float)
    fig3, ax3 = plt.subplots(figsize=(6.0, 3.6))
    ax3.hist(scores, bins=10, color="#22c55e", edgecolor="#ffffff", alpha=0.85)
    ax3.axvline(75.0, color="#5c5ff3", linestyle="--", linewidth=2, label="High-Fit Cutoff (75)")
    ax3.set_title("Histogram: Available Talent Pool Readiness", fontsize=11, fontweight="bold", color="#1a1d2e")
    ax3.set_xlabel("Candidate Readiness Score")
    ax3.set_ylabel("Candidate Count")
    ax3.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e4f0", fontsize=8.5)
    talent_hist_b64 = _fig_to_base64(fig3)

    avg_sal = float(np.mean([float(r["salary_lpa"]) for r in job_rows])) if job_rows else 0.0
    job_ready_pct = float(np.mean(scores >= 70.0) * 100.0) if len(scores) else 0.0

    return {
        "kpis": {
            "total_active_jobs": int(len(job_rows)),
            "avg_salary_lpa": round(avg_sal, 1),
            "talent_pool_size": int(len(cand_rows)),
            "job_ready_pct": round(job_ready_pct, 1),
            "top_shortage_skill": top_skills[0] if top_skills else "SQL",
        },
        "charts": {
            "skill_demand_chart": skill_gap_b64,
            "hiring_trend_line": hiring_line_b64,
            "talent_readiness_histogram": talent_hist_b64,
        },
    }
