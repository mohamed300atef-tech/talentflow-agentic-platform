"""Exportable Assessment & Career Placement Report Generator (Markdown & HTML)."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any


def generate_markdown_report(
    *,
    thread_id: str,
    turns: list[dict[str, Any]],
    hitl_item: dict[str, Any] | None = None,
) -> str:
    """Build a clean, audit-ready Markdown evaluation & placement report for a session."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    learner_id = turns[0]["learner_id"] if turns else thread_id.split("::")[0]
    total_tokens = sum(int(t.get("total_tokens", 0)) for t in turns)
    total_cost = sum(float(t.get("estimated_cost_usd", 0.0)) for t in turns)

    lines = [
        f"# TalentFlow AI — Official Session & Governance Report",
        "",
        f"- **Thread ID:** `{thread_id}`",
        f"- **Learner ID:** `{learner_id}`",
        f"- **Generated At:** {generated_at}",
        f"- **Total Turns:** {len(turns)}",
        f"- **Total Tokens Used:** {total_tokens:,} (`${total_cost:.6f}` estimated)",
        "",
        "---",
        "",
    ]

    if hitl_item:
        lines.extend(
            [
                "## Human-in-the-Loop (HITL) Governance Record",
                "",
                f"- **Learner:** {hitl_item.get('learner_name', learner_id)} ({hitl_item.get('bootcamp_track', '')})",
                f"- **Python Score:** {hitl_item.get('python_score', 'N/A')}/100",
                f"- **Target Salary:** {hitl_item.get('target_salary_egp', 'N/A')} EGP",
                f"- **Matched Partners:** {hitl_item.get('matched_partners', 'None')}",
                f"- **Status / Decision:** `{(hitl_item.get('status') or 'pending').upper()}`",
                f"- **Advisor:** {hitl_item.get('advisor_name') or 'Pending review'}",
                f"- **Advisor Notes:** {hitl_item.get('advisor_notes') or '—'}",
                "",
                "---",
                "",
            ]
        )

    lines.append("## Turn-by-Turn Execution Transcript")
    lines.append("")
    for idx, turn in enumerate(turns, start=1):
        meta = turn.get("metadata") or {}
        citations = meta.get("citations") or []
        lines.extend(
            [
                f"### Turn {idx} — Route: `{turn.get('route', 'unknown')}` ({turn.get('created_at', '')})",
                f"- **Prompt:** {turn.get('user_message', '')}",
                f"- **Latency:** {turn.get('latency_ms', 0)} ms | **Tokens:** {turn.get('total_tokens', 0)} | **Model:** `{turn.get('model_used') or 'deterministic-local'}`",
            ]
        )
        if turn.get("score") is not None:
            lines.append(f"- **Assessment Score:** `{turn['score']}/100`")
        if turn.get("security_blocked"):
            lines.append("- **Security Guardrail:** `EXPLOIT BLOCKED`")
        if citations:
            cites_str = ", ".join(f"{c.get('sprint')} / {c.get('module')}" for c in citations)
            lines.append(f"- **RAG Citations:** {cites_str}")
        lines.extend(["", "**Response:**", "", turn.get("final_response", ""), "", "---", ""])

    return "\n".join(lines).strip() + "\n"


def generate_html_report(
    *,
    thread_id: str,
    turns: list[dict[str, Any]],
    hitl_item: dict[str, Any] | None = None,
) -> str:
    """Render a print-friendly HTML report (ready for browser Print -> Save as PDF)."""
    md_text = generate_markdown_report(thread_id=thread_id, turns=turns, hitl_item=hitl_item)
    escaped = html.escape(md_text)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>TalentFlow AI Report — {html.escape(thread_id)}</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; max-width: 860px; margin: 32px auto; padding: 0 20px; color: #0f172a; line-height: 1.6; }}
    .bar {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0284c7; padding-bottom: 12px; margin-bottom: 20px; }}
    .btn {{ background: #0284c7; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
    pre {{ white-space: pre-wrap; font-family: Inter, system-ui, sans-serif; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; }}
    @media print {{ .btn {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="bar">
    <strong>TalentFlow AI — Official Evaluation &amp; Governance Report</strong>
    <button class="btn" onclick="window.print()">Print / Save PDF</button>
  </div>
  <pre>{escaped}</pre>
</body>
</html>"""
