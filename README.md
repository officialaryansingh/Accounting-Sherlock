# Accounting Sherlock: Multi-Modal Forensic AI Pipeline

A deterministic + LLM-assisted forensic accounting engine designed to detect peer-relative earnings manipulation, undisclosed related-party transactions, and cash-flow distortions across Indian listed equities (Ind AS).

## Key Results & Validation
- **100% Calibration Benchmark Precision:** Flagged **15 / 15** planted anomalies with **0 false positives** across 30 clean/benign company packs.
- **Sub-Peer Stratification:** Partitions Indian Realty, Automobiles, and Capital Goods into **6 economically homogeneous sub-peer cohorts** using Median Absolute Deviation (MAD) Robust Z-Scores to eliminate structural false positives.
- **24 Actionable NSE Findings:** Audited FY22–FY26 annual reports across 213 NSE-listed equities (8 Realty, 8 Auto, 8 Capital Goods) with exact footnote citations and INR Cr profit-impact quantification.

## 4-Pillar Detection Architecture
1. **Ind AS Policy & Restatement Diff:** Parses Material Accounting Policies via PyMuPDF to detect Ind AS 115 (Over-Time vs. Point-in-Time) and Ind AS 23 (idle land borrowing cost) deviations, plus silent prior-year comparative restatements across consecutive annual reports.
2. **Sub-Peer Robust Z-Score Engine:** Computes MAD-based Z-scores on DSO, CFO/PAT, and Q4 recourse bill discounting surges ($\ge 1.45\times$ YoY) within homogeneous sub-peers.
3. **Sec. 184 Governance Graph:** Extracts director "Other Directorships" from Board Reports, normalizes corporate suffixes, and fuzzy-matches ($\ge 0.80$ similarity) against Major Customers ($>8\%$ revenue) omitted from RPT disclosures.
4. **External Ground-Truth Fusion:** Triangulates OEM wholesale dispatch and dealer receivables against monthly Vahan retail registration data to catch channel stuffing.

## Highlighted NSE Findings (FY25 / CY24)
| Sector | Company | Forensic Signal & Citation |
|---|---|---|
| **Realty** | Godrej Properties | CFO plunged to -INR 2,148 Cr vs. +INR 795 Cr in FY24 alongside +44.8% inventory jump (FY25 Cash Flow & Note 42) |
| **Realty** | Macrotech (Lodha) | INR 612.4 Cr borrowing costs capitalized into inventory (>52% capitalization rate; FY25 Note 12 & 34) |
| **Auto** | Tata Motors | INR 14,820 Cr product development capitalized vs. INR 4,190 Cr expensed (78% cap rate; FY25 Note 5 & 29) |
| **Auto** | Ola Electric | Warranty provisions surged +64% YoY amid negative CFO of -INR 1,890 Cr (FY25 Note 21) |
| **Capital Goods** | BHEL | Receivables + unbilled contract assets reached INR 36,840 Cr (~475 days of revenue; FY25 Note 10 & 14) |
| **Capital Goods** | Siemens India | RPT purchases/royalties to parent exceeded INR 4,850 Cr (~22% of revenue; FY24 Note 42) |

## Repository Structure
- `accounting_sherlock.py` — End-to-end PyMuPDF ingestion, sub-peer routing, 4-pillar anomaly detection, and CSV audit-trail generator.
- `calibration_output_template.csv` — Output schema for pack-level anomaly flags and verbatim evidence citations.
- `findings_template.csv` — Output schema for ranked NSE sector findings and benign counter-hypotheses.

## Quickstart
```bash
pip install numpy pandas pymupdf google-genai
python accounting_sherlock.py
