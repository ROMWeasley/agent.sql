"""Deterministic Python @tool used by the 02_triage_and_fanout workflow."""

from agent_sql.handlers import tool


@tool
def format_triage_report(route: str, summary: str = "", deep_summary: str = "") -> str:
    """Format the final triage banner and review summary."""
    body = (deep_summary or summary).strip()
    return f"[TRIAGE: {route.strip().upper()}]\n{body}"
