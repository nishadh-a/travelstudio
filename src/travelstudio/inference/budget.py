"""Cumulative per-approval sub-caps (A4 photos $0.80, A5 moments $1.50). A sub-cap is a ceiling on everything a task
family has EVER spent in this catalog (confirmed calls and ':unconfirmed' timeout reservations), never a per-run
allowance: re-running a pass can only spend what is left. The project cap (`budget_usd`, $5) always wins."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubcapBudget:
    budget: float          # the Gateway budget for this run: min(project cap, ledger total + remaining sub-cap)
    ledger_total: float    # everything in the ledger (all tasks)
    task_spent: float      # this task family so far (every version, incl. unconfirmed reservations)
    remaining: float       # sub-cap left for this task family (>= 0)
    subcap: float
    project_cap: float


def task_spent(conn, task_prefix: str) -> float:
    """Ledger total for rows whose task is `<task_prefix>@...` (exact prefix: no LIKE wildcards)."""
    head = f"{task_prefix}@"
    return float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM cost_ledger WHERE substr(task, 1, ?) = ?",
                              (len(head), head)).fetchone()[0])


def subcap_budget(conn, task_prefix: str, subcap_usd: float, project_cap: float) -> SubcapBudget:
    total = float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM cost_ledger").fetchone()[0])
    spent = task_spent(conn, task_prefix)
    remaining = max(0.0, float(subcap_usd) - spent)
    return SubcapBudget(budget=min(float(project_cap), total + remaining), ledger_total=total, task_spent=spent,
                        remaining=remaining, subcap=float(subcap_usd), project_cap=float(project_cap))
