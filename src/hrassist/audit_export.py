"""Finance-Grade Audit Exports (Admin-Only CSV & Printable Executive Audit Pack HTML).

Zero external dependencies — generates RFC-4180 CSV downloads for ERP/Finance controllers
and a luxury print-to-PDF Executive Audit Dossier summarizing claims, approvals, policy
compliance acknowledgments, and user access audit logs.
"""
from __future__ import annotations

import csv
import html
import io
from datetime import datetime, timezone
from typing import Any


def export_claims_csv(claims: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Bill ID", "Submitted At", "Employee", "Email", "Grade", "Filename",
        "City", "Employee Note", "HR Review Status", "Reviewer Remark",
        "Decided By", "Decided At", "Trip Bundle ID",
    ])
    for c in claims:
        ext = c.get("extracted") or {}
        st = str(c.get("review_status") or c.get("status") or c.get("verdict") or "PENDING").upper()
        writer.writerow([
            c.get("validation_id", ""),
            c.get("ts", ""),
            c.get("user_name", ""),
            c.get("user_email", ""),
            ext.get("grade", ""),
            c.get("filename", ""),
            ext.get("city", ""),
            c.get("note", ""),
            st,
            c.get("reviewer_remark", ""),
            c.get("decided_by", ""),
            c.get("decided_at", ""),
            c.get("trip_id", ""),
        ])
    return buf.getvalue()


def export_approvals_csv(approvals: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Ticket ID", "Status", "Requester", "Domain", "Request Type", "Policy Clause",
        "Approver", "Summary", "Employee Note", "Reviewer Remark", "Created At", "Decided At",
    ])
    for a in approvals:
        writer.writerow([
            a.get("ticket_id", ""),
            a.get("status", ""),
            a.get("requester_name", ""),
            a.get("domain", ""),
            a.get("request_type", ""),
            a.get("policy_clause", ""),
            a.get("approver", ""),
            a.get("summary", ""),
            a.get("user_note", ""),
            a.get("reviewer_remark", ""),
            a.get("created_at", ""),
            a.get("decided_at", ""),
        ])
    return buf.getvalue()


def export_compliance_csv(matrix: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Notice ID", "Domain", "Version", "Action", "Title", "Summary",
        "Published At", "Acknowledged", "Total Employees", "Compliance %", "Pending Employees",
    ])
    for n in matrix.get("notices") or []:
        pending_str = "; ".join(f"{p['name']} <{p['email']}>" for p in (n.get("pending_employees") or []))
        writer.writerow([
            n.get("notice_id", ""),
            n.get("domain", ""),
            n.get("version_after", ""),
            n.get("action", ""),
            n.get("title", ""),
            n.get("summary", ""),
            n.get("created_at", ""),
            n.get("acknowledged_count", 0),
            n.get("total_employees", 0),
            n.get("compliance_pct", 0.0),
            pending_str,
        ])
    return buf.getvalue()


def export_audit_pack_html(
    *,
    active_version: str,
    active_domains: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    approvals: list[dict[str, Any]],
    compliance_matrix: dict[str, Any],
    users_summary: dict[str, Any],
) -> str:
    gen_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tot_approved = sum(1 for c in claims if str(c.get("review_status") or c.get("status") or c.get("verdict") or "").upper() == "APPROVED")
    tot_rejected = sum(1 for c in claims if str(c.get("review_status") or c.get("status") or c.get("verdict") or "").upper() == "REJECTED")
    tot_pending_bills = len(claims) - tot_approved - tot_rejected
    pending_apr = sum(1 for a in approvals if a.get("status") == "PENDING")
    comp_pct_raw = compliance_matrix.get("overall_compliance_pct")
    comp_pct_display = f"{float(comp_pct_raw):.1f}%" if comp_pct_raw is not None else "N/A"

    esc = html.escape
    claim_rows = "".join(
        f"<tr><td>{esc(str(c.get('validation_id','')))}</td>"
        f"<td>{esc(str(c.get('user_name','—')))}</td>"
        f"<td>{esc(str(c.get('filename','—')))}</td>"
        f"<td>{esc(str((c.get('extracted') or {}).get('city','—')))}</td>"
        f"<td><strong>{esc(str(c.get('review_status') or c.get('status') or c.get('verdict') or 'PENDING').upper())}</strong></td>"
        f"<td>{esc(str(c.get('reviewer_remark') or c.get('note') or '—'))}</td></tr>"
        for c in claims[:40]
    ) or "<tr><td colspan='6' style='color:#6b7280'>No submitted bills recorded yet.</td></tr>"

    apr_rows = "".join(
        f"<tr><td>{esc(str(a.get('ticket_id','')))}</td>"
        f"<td>{esc(str(a.get('requester_name','—')))}</td>"
        f"<td>{esc(str(a.get('request_type','')))}</td>"
        f"<td>Clause {esc(str(a.get('policy_clause','—')))}</td>"
        f"<td><strong>{esc(str(a.get('status','')))}</strong></td>"
        f"<td>{esc(str(a.get('reviewer_remark') or a.get('summary') or ''))}</td></tr>"
        for a in approvals[:40]
    ) or "<tr><td colspan='6' style='color:#6b7280'>No approval tickets recorded yet.</td></tr>"

    comp_rows = "".join(
        f"<tr><td>{esc(str(n.get('notice_id','')))}</td>"
        f"<td>{esc(str(n.get('domain','')))} (v{esc(str(n.get('version_after','')))})</td>"
        f"<td>{esc(str(n.get('title','')))}</td>"
        f"<td>{int(n.get('acknowledged_count') or 0)} / {int(n.get('total_employees') or 0)} ({float(n.get('compliance_pct') or 0):.1f}%)</td></tr>"
        for n in (compliance_matrix.get("notices") or [])[:25]
    ) or "<tr><td colspan='4' style='color:#6b7280'>No policy notices published yet.</td></tr>"

    dom_pills = ", ".join(esc(str(d.get("label") or d.get("domain"))) for d in active_domains)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>HeyHR Executive Audit Pack — {gen_ts}</title>
<style>
  body {{ font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; color: #161d3b; background: #faf7f0; margin: 0; padding: 32px; }}
  .sheet {{ max-width: 980px; margin: 0 auto; background: #fdfbf6; border: 1px solid #dfd8c8; border-radius: 12px; padding: 36px 40px; }}
  .head {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #d97757; padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; font-size: 26px; margin: 0; font-weight: 700; color: #161d3b; }}
  .meta {{ font-size: 12px; color: #566080; text-align: right; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }}
  .kpi {{ border: 1px solid #dfd8c8; border-top: 2px solid #d97757; border-radius: 8px; padding: 14px 16px; background: #f6f1e6; }}
  .kpi-l {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: #566080; }}
  .kpi-v {{ font-size: 22px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; color: #161d3b; }}
  h2 {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; font-size: 17px; font-weight: 600; margin: 24px 0 10px; border-bottom: 1px solid #dfd8c8; padding-bottom: 6px; color: #161d3b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e6e0d2; text-align: left; }}
  th {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #566080; background: #f3eee3; }}
  .print-btn {{ background: #d97757; color: #0b1026; font-weight: 600; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ border: none; padding: 0; }} .print-btn {{ display: none; }} }}
</style>
</head>
<body>
<div class="sheet">
  <div class="head">
    <div>
      <h1>HeyHR &middot; Executive Finance &amp; HR Audit Dossier</h1>
      <div style="font-size:12px;color:#5b606d;margin-top:4px;">Active Handbook v{esc(active_version)} &middot; Policies: {dom_pills}</div>
    </div>
    <div class="meta">
      <div>Generated: {gen_ts}</div>
      <div>Storage: {esc(str((users_summary.get('storage') or {}).get('backend_label','Neon Postgres')))}</div>
      <button class="print-btn" style="margin-top:8px" onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-l">Submitted Bills</div><div class="kpi-v">{len(claims)} ({tot_pending_bills} pending)</div></div>
    <div class="kpi"><div class="kpi-l">Bills Approved</div><div class="kpi-v">{tot_approved}</div></div>
    <div class="kpi"><div class="kpi-l">Bills Rejected</div><div class="kpi-v">{tot_rejected}</div></div>
    <div class="kpi"><div class="kpi-l">Policy Compliance</div><div class="kpi-v">{comp_pct_display}</div></div>
  </div>
  <h2>1. Submitted Bills &amp; HR Review Ledger ({len(claims)} Records)</h2>
  <table><thead><tr><th>Bill ID</th><th>Employee</th><th>Filename</th><th>City</th><th>HR Status</th><th>Notes / Remark</th></tr></thead><tbody>{claim_rows}</tbody></table>
  <h2>2. Approvals &amp; Exception Queue ({len(approvals)} Total &middot; {pending_apr} Pending)</h2>
  <table><thead><tr><th>Ticket</th><th>Employee</th><th>Type</th><th>Clause</th><th>Status</th><th>Notes / Remark</th></tr></thead><tbody>{apr_rows}</tbody></table>
  <h2>3. Policy Change Read-Acknowledgment Matrix</h2>
  <table><thead><tr><th>Notice</th><th>Policy</th><th>Change Title</th><th>Sign-Off Rate</th></tr></thead><tbody>{comp_rows}</tbody></table>
</div>
</body>
</html>
"""
