# Step 1 Dashboard: Earnings vs In-Personness by Major

This Streamlit app builds a student-facing major comparison dashboard using:
- Census PSEO Earnings View (`timeseries/pseo/earnings`)
- Census PSEO Flows View (`timeseries/pseo/flows`)
- BLS CPS Telework Table A-42 (`cpseea42.htm`)

## How it works
- Pulls PSEO earnings by CIP major (2-digit level).
- Pulls PSEO major-to-industry graduate flows.
- Pulls BLS industry telework shares and converts to in-person share (`1 - telework_share`).
- Maps NAICS industries to BLS industry groups.
- Computes major-level in-personness index as:

`sum_over_industries(major_industry_employment_share * industry_in_person_share)`

- Plots median earnings vs in-personness by major.

## Run
```bash
cd /Users/mia/major_dashboard_step1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Requires internet access to query Census/BLS endpoints.
- Telework rates are read from the latest published BLS CPS Table A-42 page.
- NAICS -> BLS grouping is a crosswalk approximation for this exercise.
- If BLS blocks access (HTTP 403), the app falls back to built-in March 2026 Table A-42 rates.

## Step 2 Extensions Included
- Earnings risk columns (`P25`, `P50`, `P75`, `IQR`) when available from PSEO.
- Additional comparison fields:
  - `ai_exposure`
  - `completion_rate`
  - `median_debt`
  - `employment_rate`
- Optional CSV upload to enrich majors by `CIPCODE`.
- Optional live debt auto-fill from College Scorecard API (requires API key).

Expected enrichment CSV columns:
`CIPCODE,ai_exposure,completion_rate,median_debt,employment_rate`

Template file included:
`enrichment_template.csv`
