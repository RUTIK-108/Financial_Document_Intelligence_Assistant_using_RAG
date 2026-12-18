"""Generate a sample annual report PDF for a FICTIONAL company, so the project runs end to end
without hunting for real filings. One section per page, so the eval set can reference pages.

Usage:  python scripts/make_sample_report.py
Output: data/sample/northwind_annual_report_fy2024.pdf
"""
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "sample" / "northwind_annual_report_fy2024.pdf"

PAGES = [
    ("Northwind Analytics Inc. - Annual Report, Fiscal Year 2024", [
        "This is a sample report for a fictional company, created for demonstration purposes only.",
        "Letter to Shareholders",
        "Fiscal 2024 was a record year for Northwind Analytics. Total revenue reached $4,812.5 million, "
        "an increase of 12.4% from $4,281.6 million in fiscal 2023. Growth was led by our Cloud Services "
        "segment, which now represents more than 60% of total revenue.",
        "Operating income rose to $1,021.9 million, and operating margin expanded to 21.2% from 20.0% in the "
        "prior year. Diluted earnings per share were $3.91, compared with $3.24 in fiscal 2023.",
        "We ended the year with 14,200 employees across 23 countries. We returned $736.1 million to "
        "shareholders through share repurchases and dividends while continuing to invest in research and "
        "development.",
        "- The Board of Directors",
    ]),
    ("Management's Discussion and Analysis - Revenue", [
        "Revenue by segment (in millions of US dollars)",
        "TABLE",
        "Cloud Services revenue grew 16.3% year over year, driven by new enterprise customers and higher "
        "consumption of our data platform. Net revenue retention for cloud customers was 118%.",
        "Enterprise Software revenue increased 6.7%, reflecting price increases on maintenance contracts, "
        "partly offset by lower perpetual license sales as customers migrate to the cloud.",
        "Consulting revenue increased 7.7%, supported by implementation projects for new cloud customers.",
        "Recurring revenue (cloud subscriptions and software maintenance) accounted for 84% of total revenue "
        "in fiscal 2024, compared with 81% in fiscal 2023.",
    ]),
    ("Management's Discussion and Analysis - Profitability", [
        "Gross margin improved to 61.8% in fiscal 2024 from 59.2% in fiscal 2023, mainly because of better "
        "data-center utilisation and a higher share of high-margin cloud subscriptions.",
        "Research and development expense was $698.0 million (14.5% of revenue), compared with $612.3 million "
        "in fiscal 2023. Sales and marketing expense was $1,010.6 million (21.0% of revenue).",
        "Operating income was $1,021.9 million, up 19.3% from $856.3 million in fiscal 2023. "
        "Operating margin was 21.2%, compared with 20.0% in the prior year.",
        "Net income was $782.4 million, compared with $655.0 million in fiscal 2023. The effective tax rate "
        "was 19.6%. Diluted earnings per share were $3.91 on 200.1 million weighted average diluted shares, "
        "compared with $3.24 on 202.2 million shares in fiscal 2023.",
    ]),
    ("Liquidity and Capital Resources", [
        "As of December 31, 2024, cash and cash equivalents were $1,236.4 million and total debt was "
        "$2,150.0 million, resulting in net debt of $913.6 million. Our $750.0 million revolving credit "
        "facility was undrawn at year end.",
        "Cash flow from operating activities was $1,156.3 million. Capital expenditures, mainly for data-center "
        "capacity, were $344.0 million, resulting in free cash flow of $812.3 million.",
        "During fiscal 2024 we repurchased 2.4 million shares for $400.0 million under our share repurchase "
        "program, and paid dividends of $336.1 million. The quarterly dividend was $0.42 per share. "
        "$1.1 billion remains available under the current repurchase authorisation.",
        "In March 2024 we issued $500.0 million of senior notes due 2031 with a coupon of 5.25%, and used the "
        "proceeds to repay notes maturing in 2025.",
    ]),
    ("Risk Factors", [
        "Foreign currency risk: approximately 38% of our revenue is generated outside the United States, "
        "mainly in euros, British pounds and Japanese yen. A 10% strengthening of the US dollar would have "
        "reduced fiscal 2024 revenue by about $180 million.",
        "Interest rate risk: $400.0 million of our debt bears interest at floating rates. A 100 basis point "
        "increase in rates would increase annual interest expense by about $4.0 million.",
        "Customer concentration: our ten largest customers accounted for 18% of revenue. No single customer "
        "accounted for more than 5% of revenue.",
        "Cybersecurity: a breach of our cloud platform could expose customer data, damage our reputation and "
        "lead to regulatory penalties. We maintain SOC 2 Type II and ISO 27001 certifications.",
        "Competition: we compete with large cloud providers that have greater resources and may bundle "
        "analytics products at lower prices.",
    ]),
    ("Fiscal 2025 Outlook", [
        "For fiscal 2025 we expect total revenue of $5,250 million to $5,400 million, representing growth of "
        "9% to 12%. We expect Cloud Services revenue growth of 14% to 17%.",
        "We expect operating margin of 22.0% to 23.0% and diluted earnings per share of $4.25 to $4.45.",
        "Capital expenditures are expected to be approximately $380 million, and we expect free cash flow of "
        "at least $900 million.",
        "This outlook assumes no significant change in foreign exchange rates and excludes the impact of any "
        "future acquisitions.",
    ]),
]

SEGMENTS = [
    ("Segment", "FY2024", "FY2023", "Change"),
    ("Cloud Services", "2,905.3", "2,498.1", "16.3%"),
    ("Enterprise Software", "1,402.7", "1,315.0", "6.7%"),
    ("Consulting", "504.5", "468.5", "7.7%"),
    ("Total revenue", "4,812.5", "4,281.6", "12.4%"),
]


def main() -> None:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    for title, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.multi_cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        for para in paragraphs:
            if para == "TABLE":
                widths = (70, 35, 35, 30)
                for r, row in enumerate(SEGMENTS):
                    pdf.set_font("Helvetica", "B" if r in (0, len(SEGMENTS) - 1) else "", 11)
                    for w, cell in zip(widths, row):
                        pdf.cell(w, 7, cell, border=1)
                    pdf.ln(7)
                pdf.ln(4)
                continue
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, para, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Wrote {OUT} ({len(PAGES)} pages)")


if __name__ == "__main__":
    main()
