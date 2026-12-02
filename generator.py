"""
Stage 1: Synthetic Financial Chart & Ground-Truth Generator
-----------------------------------------------------------
Programmatically generates clean financial bar charts (grouped_bar and
revenue_vs_expense) alongside multi-step arithmetic questions and exact
ground-truth answers in dataset/tasks.json.
"""

import os
import json
import random
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("dataset/images", exist_ok=True)

COMPANIES = ["Alpha Corp", "Beta Tech", "Gamma Fin", "Delta Infra", "Omega Retail"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]  # 4 financial quarters (3 months each)


def generate_grouped_bar_task(task_id: int) -> dict:
    """Generates a multi-company quarterly revenue bar chart + multi-step math question."""
    selected_companies = random.sample(COMPANIES, 3)

    data = {
        comp: [random.randint(25, 115) for _ in QUARTERS]
        for comp in selected_companies
    }

    x = np.arange(len(QUARTERS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, comp in enumerate(selected_companies):
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, data[comp], width, label=comp, color=colors[idx])

        # Annotate exact numeric value above each bar
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_title(f"Quarterly Revenue Comparison (FY 2026) - Report #{task_id}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Revenue (in INR Crores)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(QUARTERS, fontsize=10)
    ax.set_ylim(0, 140)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    img_path = f"dataset/images/task_{task_id}_clean.png"
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close(fig)

    # Create a multi-step comparison question with exact ground truth
    comp_a, comp_b = random.sample(selected_companies, 2)
    q_idx1, q_idx2 = random.sample(range(4), 2)
    q1_name, q2_name = QUARTERS[q_idx1], QUARTERS[q_idx2]

    sum_a = data[comp_a][q_idx1] + data[comp_a][q_idx2]
    sum_b = data[comp_b][q_idx1] + data[comp_b][q_idx2]
    ground_truth = sum_a - sum_b

    question = (
        f"Calculate the difference between the combined revenue of {comp_a} in {q1_name} & {q2_name} "
        f"and the combined revenue of {comp_b} in {q1_name} & {q2_name} (in INR Crores). "
        f"Return only the numeric value (can be negative)."
    )

    return {
        "task_id": task_id,
        "chart_type": "grouped_bar",
        "clean_image": img_path,
        "question": question,
        "ground_truth": ground_truth,
        "raw_data": data,
    }


def generate_profit_loss_task(task_id: int) -> dict:
    """Generates a Revenue vs Expense chart + annual Net Profit question."""
    company = random.choice(COMPANIES)
    revenue = [random.randint(60, 150) for _ in QUARTERS]
    expense = [random.randint(30, 110) for _ in QUARTERS]

    x = np.arange(len(QUARTERS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    bars1 = ax.bar(x - width / 2, revenue, width, label="Revenue", color="#2b5c8f")
    bars2 = ax.bar(x + width / 2, expense, width, label="Operating Expense", color="#d95f02")

    # Annotate exact numeric value above each bar
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(f"{company} - Revenue vs Expense (FY 2026)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Amount (in INR Crores)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(QUARTERS)
    ax.set_ylim(0, 175)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    img_path = f"dataset/images/task_{task_id}_clean.png"
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close(fig)

    # Calculate total annual net profit across all 4 quarters
    net_profits = [r - e for r, e in zip(revenue, expense)]
    total_net_profit = sum(net_profits)

    question = (
        f"Based on the chart for {company}, calculate the total annual Net Profit "
        f"(Total Revenue minus Total Operating Expense) across all four quarters (Q1 to Q4) in INR Crores. "
        f"Return only the numeric value."
    )

    return {
        "task_id": task_id,
        "chart_type": "revenue_vs_expense",
        "clean_image": img_path,
        "question": question,
        "ground_truth": total_net_profit,
        "raw_data": {"revenue": revenue, "expense": expense, "quarterly_profit": net_profits},
    }


def build_dataset(num_tasks: int = 10):
    """Alternates between grouped_bar and revenue_vs_expense tasks and saves metadata to tasks.json."""
    tasks = []
    for i in range(1, num_tasks + 1):
        task = generate_grouped_bar_task(i) if i % 2 == 1 else generate_profit_loss_task(i)
        tasks.append(task)
        print(f"[+] Generated Task {i}: {task['chart_type']} | Answer: {task['ground_truth']}")

    with open("dataset/tasks.json", "w") as f:
        json.dump(tasks, f, indent=2)
    print(f"\nSaved {len(tasks)} tasks to dataset/tasks.json")


if __name__ == "__main__":
    build_dataset(10)