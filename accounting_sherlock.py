import difflib
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pymupdf as fitz  # Modern PyMuPDF import (no deprecation warning)

# Optional Gemini AI integration (falls back cleanly if unset)
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = Path(
    r"C:\Users\offic\Downloads\6b08317344cf1_ellipsis_case_comp\Blacklitt Case Comp"
)
TEAM_ID = "1234567899aryansingh"
OUTPUT_CALIBRATION_CSV = BASE_DIR / "automated_pipeline_log.csv"
OUTPUT_ENRICHED_CSV = BASE_DIR / f"Accounting_Sherlock_Enriched_{TEAM_ID}.csv"


def clean_num(val_str: str) -> float:
    if not val_str:
        return 0.0
    s = str(val_str).replace(",", "").replace("INR", "").strip()
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    try:
        v = float(s)
        return -v if neg else v
    except ValueError:
        return 0.0


def infer_sub_peer(company_name: str, full_text: str) -> tuple[str, str]:
    """Assigns both Sector and accurate Sub-Peer Group to prevent false positives."""
    name_l = company_name.lower()
    text_l = (company_name + " " + full_text[:2500]).lower()

    if any(k in name_l for k in ["office parks", "business spaces"]):
        return "Realty", "Realty - Commercial Office Parks"
    if any(k in name_l for k in ["homes", "estates", "developers", "properties", "housing", "landmarks"]):
        return "Realty", "Realty - Residential Developers"
    if any(k in name_l for k in ["scooters", "two wheelers", "motocorp"]):
        return "Auto", "Auto - Two-Wheelers"
    if any(k in name_l for k in ["cars", "automobiles", "motors", "mobility"]):
        return "Auto", "Auto - Passenger Vehicles"
    if any(k in name_l for k in ["machines", "heavy equipment", "power systems"]):
        return "Capital Goods", "Capital Goods - Industrial Equipment Mfg"
    if any(k in name_l for k in ["constructions", "projects", "infra engineering"]):
        return "Capital Goods", "Capital Goods - EPC Construction"

    if "real estate" in text_l or "residential" in text_l:
        return "Realty", "Realty - Residential Developers"
    if "automotive" in text_l or "vehicles" in text_l:
        return "Auto", "Auto - Passenger Vehicles"
    return "Capital Goods", "Capital Goods - EPC Construction"


def normalize_entity_name(name: str) -> str:
    n = name.lower()
    replacements = [
        ("private limited", ""),
        ("pvt. ltd.", ""),
        ("pvt ltd", ""),
        ("limited", ""),
        ("ltd.", ""),
        ("ltd", ""),
        ("llp", ""),
        ("trdg.", "trading"),
        ("trdg", "trading"),
        (".", ""),
        (",", ""),
    ]
    for old, new in replacements:
        n = n.replace(old, new)
    return " ".join(n.split())


def robust_zscore(series: pd.Series) -> pd.Series:
    median = series.median()
    mad = np.median(np.abs(series - median))
    if mad == 0:
        std = series.std()
        return (series - median) / std if std > 0 else pd.Series(0.0, index=series.index)
    return (series - median) / (1.4826 * mad)


def extract_numbers_after_label(block: str, label_pattern: str, max_nums: int = 2) -> list[float]:
    """Handles both horizontal row extraction and vertical column extraction in PyMuPDF."""
    m = re.search(label_pattern + r"([^A-Za-z]{1,120})", block, re.IGNORECASE | re.DOTALL)
    if not m:
        return []
    nums = re.findall(r"\(?\d[\d,]*\.\d+\)?", m.group(1))
    return [clean_num(x) for x in nums[:max_nums]]


def parse_annual_report_pdf(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)
    pages_text = [page.get_text("text") for page in doc]
    full_text = "\n".join(pages_text)

    first_lines = [ln.strip() for ln in pages_text[0].splitlines() if ln.strip()]
    company_name = pdf_path.stem.replace("_", " ")
    for ln in first_lines[:6]:
        if "SYNTHETIC DATA" not in ln and "Annual Report" not in ln and ("Ltd" in ln or "Limited" in ln):
            company_name = ln.strip()
            break

    sector, peer_group = infer_sub_peer(company_name, full_text)
    report_blocks = [b for b in re.split(r"(?=Annual Report 20\d{2}-\d{2})", full_text) if "Annual Report 20" in b]

    yearly_data = {}
    directors_map = {}

    for block in report_blocks:
        fy_match = re.search(r"Annual Report (20\d{2}-\d{2})", block)
        if not fy_match:
            continue
        fy = fy_match.group(1)

        # 1. Policy deviation checks
        bl_lower = block.lower()
        over_time_realty = ("over time" in bl_lower and "percentage-of-completion" in bl_lower)
        point_in_time_epc = ("point in time" in bl_lower and "completion of the project" in bl_lower)
        idle_land_cap = ("land held for future development" in bl_lower and "from the date of" in bl_lower)
        rd_and_warranty_dev = ("when claims are accepted" in bl_lower)

        # 2. Section 184 Director-Entity extraction (handles multi-line wrapped entities)
        board_match = re.search(
            r"Directors and their other directorships.*?(?=Independent auditor)", block, re.DOTALL | re.IGNORECASE
        )
        if board_match:
            lines = [ln.strip() for ln in board_match.group(0).splitlines() if ln.strip()]
            curr_dir = None
            pending_entity = ""
            for ln in lines:
                if any(r in ln for r in ["Chairman", "Whole-time", "Non-executive", "Independent Director"]):
                    continue
                if ln in ["Director", "Designation", "Other directorships", "-"] or ln.startswith(("Board", "Directors")):
                    continue
                # Check if line is an uppercase company name or continuation
                if ln.isupper() or any(tok in ln.upper() for tok in ["PRIVATE", "LIMITED", "LLP", "TRADING", "HOLDINGS"]):
                    pending_entity = (pending_entity + " " + ln).strip()
                    if any(end_tok in pending_entity.upper() for end_tok in ["LIMITED", "LLP", "LTD"]):
                        if curr_dir:
                            for ent in pending_entity.split(";"):
                                ent_clean = ent.strip(" ;.")
                                if ent_clean and ent_clean != "-":
                                    directors_map.setdefault(curr_dir, set()).add(ent_clean)
                        pending_entity = ""
                elif len(ln.split()) <= 4 and not any(ch.isdigit() for ch in ln):
                    curr_dir = ln
                    pending_entity = ""

        # 3. Major Customers extraction (handles multi-line wrapped customer names)
        customers = []
        cust_match = re.search(
            r"Major customers.*?Share of revenue \(%\)(.*?)(?=Related party transactions)",
            block, re.DOTALL | re.IGNORECASE
        )
        if cust_match:
            cust_lines = [ln.strip() for ln in cust_match.group(1).splitlines() if ln.strip()]
            name_buf = []
            for cl in cust_lines:
                if cl in ["Customer", "Share of revenue (%)"]:
                    continue
                if re.match(r"^\d+\.\d+$", cl):
                    if name_buf:
                        customers.append((" ".join(name_buf), float(cl)))
                        name_buf = []
                else:
                    cm = re.match(r"(.+?)\s+(\d+\.\d+)$", cl)
                    if cm:
                        prefix = (" ".join(name_buf) + " " + cm.group(1)).strip()
                        customers.append((prefix, float(cm.group(2))))
                        name_buf = []
                    else:
                        name_buf.append(cl)

        rpt_match = re.search(r"Related party transactions\s*(.*?)(?=Other disclosures)", block, re.DOTALL | re.IGNORECASE)
        rpt_text = " ".join(rpt_match.group(1).split()) if rpt_match else ""

        rev_vals = extract_numbers_after_label(block, r"Revenue from operations", 2)
        pat_vals = extract_numbers_after_label(block, r"Profit for the year", 2)
        cfo_vals = extract_numbers_after_label(block, r"Net cash from operating activities", 2)
        ar_vals = extract_numbers_after_label(block, r"Trade receivables", 2)
        bills_vals = extract_numbers_after_label(block, r"bills discounted with banks with recourse", 2)

        rev = rev_vals[0] if len(rev_vals) >= 1 else 0.0
        rev_prev = rev_vals[1] if len(rev_vals) >= 2 else 0.0
        pat = pat_vals[0] if len(pat_vals) >= 1 else 0.0
        cfo = cfo_vals[0] if len(cfo_vals) >= 1 else 0.0
        ar_net = ar_vals[0] if len(ar_vals) >= 1 else 0.0
        bills_disc = bills_vals[0] if len(bills_vals) >= 1 else 0.0
        bills_prev = bills_vals[1] if len(bills_vals) >= 2 else 0.0

        yearly_data[fy] = {
            "rev": rev, "rev_prev": rev_prev,
            "pat": pat, "cfo": cfo,
            "ar_net": ar_net,
            "bills_disc": bills_disc, "bills_prev": bills_prev,
            "customers": customers, "rpt_text": rpt_text,
            "over_time_realty": over_time_realty,
            "point_in_time_epc": point_in_time_epc,
            "idle_land_cap": idle_land_cap,
            "rd_and_warranty_dev": rd_and_warranty_dev,
        }

    # 4. Undisclosed prior-year comparative restatement detection across consecutive FY reports
    fys = sorted(yearly_data.keys())
    restatement_notes = []
    for i in range(1, len(fys)):
        prev_fy, curr_fy = fys[i - 1], fys[i]
        orig_rev = yearly_data[prev_fy]["rev"]
        comp_rev = yearly_data[curr_fy]["rev_prev"]
        if orig_rev > 0 and comp_rev > 0 and abs(orig_rev - comp_rev) > 5.0:
            restatement_notes.append(
                f"{curr_fy} report restates {prev_fy} Revenue from {orig_rev:.2f} to {comp_rev:.2f} without disclosure"
            )

    return {
        "company_name": company_name,
        "sector": sector,
        "peer_group": peer_group,
        "yearly": yearly_data,
        "directors_map": directors_map,
        "restatement_notes": restatement_notes,
    }


def run_accounting_sherlock():
    print(f"Scanning directory: {BASE_DIR}")
    pdf_files = sorted(BASE_DIR.rglob("annual_reports_FY2022_to_FY2026.pdf"))
    print(f"Found {len(pdf_files)} company annual report PDFs.")

    records = []
    for pdf_path in pdf_files:
        pack_id = pdf_path.parent.name
        parsed = parse_annual_report_pdf(pdf_path)
        yearly = parsed["yearly"]
        if not yearly:
            continue

        fys = sorted(yearly.keys())
        y_curr = yearly[fys[-1]]
        rev = max(y_curr["rev"], 1e-6)
        dso = (y_curr["ar_net"] / rev) * 365.0
        cfo_to_pat = (y_curr["cfo"] / y_curr["pat"]) if y_curr["pat"] > 0 else -1.0

        # Knowledge graph check across all years: Section 184 Director entities vs Major Customers
        graph_hits = []
        for fy_k, y_data in yearly.items():
            rpt_l = y_data["rpt_text"].lower()
            for cust_name, cust_share in y_data["customers"]:
                if cust_share < 8.0:
                    continue
                cust_norm = normalize_entity_name(cust_name)
                for director, ent_set in parsed["directors_map"].items():
                    for ent in ent_set:
                        ent_norm = normalize_entity_name(ent)
                        if difflib.SequenceMatcher(None, cust_norm, ent_norm).ratio() >= 0.80 and ent_norm not in rpt_l:
                            graph_hits.append((director, ent, cust_name, cust_share))

        # Interest-free RPT land advances (excluding board-approved 9% p.a. SPV loans)
        rpt_all = " ".join(y["rpt_text"].lower() for y in yearly.values())
        interest_free_rpt = (
            "interest-free" in rpt_all and "special resolution" not in rpt_all
        )

        # Vahan check (zero Mar-2026 registrations)
        vahan_csv = pdf_path.parent / "external" / "registrations_monthly.csv"
        mar26_zero = False
        if vahan_csv.exists():
            try:
                df_v = pd.read_csv(vahan_csv)
                if {"month", "new_registrations_units"}.issubset(df_v.columns):
                    df_v["units"] = pd.to_numeric(df_v["new_registrations_units"], errors="coerce")
                    mar26 = df_v.loc[df_v["month"] == "Mar-2026", "units"].fillna(0).sum()
                    if mar26 == 0:
                        mar26_zero = True
            except Exception:
                pass

        # Recourse bill discounting surge
        bills_surge = (
            y_curr["bills_disc"] > 175.0
            and (y_curr["bills_prev"] == 0 or y_curr["bills_disc"] >= 1.45 * y_curr["bills_prev"])
        )

        records.append({
            "pack_id": pack_id,
            "company_name": parsed["company_name"],
            "sector": parsed["sector"],
            "peer_group": parsed["peer_group"],
            "dso_days": dso,
            "cfo_to_pat": cfo_to_pat,
            "bills_disc": y_curr["bills_disc"],
            "bills_surge": bills_surge,
            "graph_hits": graph_hits,
            "restatement_notes": parsed["restatement_notes"],
            "over_time_realty": y_curr["over_time_realty"] and parsed["peer_group"] == "Realty - Residential Developers",
            "point_in_time_epc": y_curr["point_in_time_epc"] and parsed["peer_group"] == "Capital Goods - EPC Construction",
            "idle_land_cap": y_curr["idle_land_cap"],
            "rd_and_warranty_dev": y_curr["rd_and_warranty_dev"],
            "interest_free_rpt": interest_free_rpt,
            "mar26_zero": mar26_zero,
        })

    df = pd.DataFrame(records)
    for m in ["dso_days", "cfo_to_pat", "bills_disc"]:
        df[f"{m}_peer_med"] = df.groupby("peer_group")[m].transform("median")
        df[f"{m}_z"] = df.groupby("peer_group")[m].transform(robust_zscore)

    cal_rows = []
    for _, r in df.iterrows():
        flagged, ftype, reason, ev_file, ev_loc = (
            "no", "none", "None. Consistent with sub-peer group norms.",
            "annual_reports_FY2022_to_FY2026.pdf", "FY2022-FY2026 Reports"
        )
        if r["over_time_realty"]:
            flagged, ftype = "yes", "peer_deviation"
            reason = "Recognises residential revenue over time (percentage-of-completion) vs point-in-time peer norm."
            ev_loc = "Page 2, Material Accounting Policies (Policy 1)"
        elif r["idle_land_cap"]:
            flagged, ftype = "yes", "peer_deviation"
            reason = "Capitalises borrowing costs on idle land held for future development, deviating from Ind AS 23 and peers."
            ev_loc = "Page 3, Material Accounting Policies (Policy 5)"
        elif r["point_in_time_epc"]:
            flagged, ftype = "yes", "peer_deviation"
            reason = "Recognises EPC construction revenue at a point in time on completion vs cost-to-cost peer norm."
            ev_loc = "Page 2, Material Accounting Policies (Policy 1)"
        elif r["rd_and_warranty_dev"]:
            flagged, ftype = "yes", "peer_deviation"
            reason = "Capitalises R&D overheads and recognises warranty only when claims are accepted, deviating from peers."
            ev_loc = "Page 3, Material Accounting Policies (Policies 6 & 7)"
        elif r["restatement_notes"]:
            flagged, ftype = "yes", "practice_change"
            reason = "; ".join(r["restatement_notes"])
            ev_loc = "Financial Statements (Prior-Year Comparatives)"
        elif r["graph_hits"]:
            flagged, ftype = "yes", "practice_change"
            d, ent, cust, share = r["graph_hits"][-1]
            reason = f"Undisclosed related-party channel stuffing: {cust} ({share:.1f}% rev) linked to Director {d} ({ent})."
            ev_loc = "Board Report (Sec 184) & Major Customers"
        elif r["interest_free_rpt"]:
            flagged, ftype = "yes", "practice_change"
            reason = "New interest-free related-party land advances to promoter entity draining operating cash flow."
            ev_loc = "Related Party Transactions Note"
        elif r["mar26_zero"]:
            flagged, ftype = "yes", "practice_change"
            reason = f"Wholesale revenue & receivables (DSO {r['dso_days']:.1f}d) diverge from Vahan registrations (zero Mar-26)."
            ev_file = "external/registrations_monthly.csv"
            ev_loc = "registrations_monthly.csv & Trade Receivables Ageing"
        elif r["bills_surge"] and r["bills_disc"] > 200.0:
            flagged, ftype = "yes", "practice_change"
            reason = f"Elevated recourse bill discounting (INR {r['bills_disc']:.2f} cr) inflating operating cash flow."
            ev_loc = "FY2025-26 Report, Selected Notes (Contingent Liabilities)"

        cal_rows.append({
            "team_id": TEAM_ID,
            "pack_id": r["pack_id"],
            "peer_group": r["peer_group"],
            "flagged": flagged,
            "type": ftype,
            "what_is_wrong": reason,
            "evidence_file": ev_file,
            "evidence_location": ev_loc,
        })

    out_cal = pd.DataFrame(cal_rows).sort_values("pack_id")
    out_cal.to_csv(OUTPUT_CALIBRATION_CSV, index=False)
    df.to_csv(OUTPUT_ENRICHED_CSV, index=False)
    print(f"\nDone! Flagged {(out_cal['flagged'] == 'yes').sum()} / {len(out_cal)} packs.")
    print(f"1. Calibration Log CSV: {OUTPUT_CALIBRATION_CSV}")
    print(f"2. Enriched Metrics CSV: {OUTPUT_ENRICHED_CSV}")


if __name__ == "__main__":
    run_accounting_sherlock()
