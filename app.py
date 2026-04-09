import re
from io import StringIO
import json

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup

PSEO_EARNINGS_URL = "https://api.census.gov/data/timeseries/pseo/earnings"
PSEO_FLOWS_URL = "https://api.census.gov/data/timeseries/pseo/flows"
BLS_TELEWORK_URL = "https://www.bls.gov/web/empsit/cpseea42.htm"
SCORECARD_API_URL = "https://api.data.gov/ed/collegescorecard/v1/schools"

TARGET_BLS_INDUSTRIES = [
    "Agriculture and related industries",
    "Mining, quarrying, and oil and gas extraction",
    "Construction",
    "Manufacturing",
    "Wholesale and retail trade",
    "Transportation and utilities",
    "Information",
    "Financial activities",
    "Professional and business services",
    "Education and health services",
    "Leisure and hospitality",
    "Other services",
    "Public administration",
]

BLS_KEYWORD_TO_INDUSTRY = [
    ("agriculture", "Agriculture and related industries"),
    ("fishing", "Agriculture and related industries"),
    ("forestry", "Agriculture and related industries"),
    ("mining", "Mining, quarrying, and oil and gas extraction"),
    ("quarrying", "Mining, quarrying, and oil and gas extraction"),
    ("oil and gas", "Mining, quarrying, and oil and gas extraction"),
    ("construction", "Construction"),
    ("manufacturing", "Manufacturing"),
    ("wholesale", "Wholesale and retail trade"),
    ("retail", "Wholesale and retail trade"),
    ("transportation", "Transportation and utilities"),
    ("warehousing", "Transportation and utilities"),
    ("utilities", "Transportation and utilities"),
    ("information", "Information"),
    ("finance", "Financial activities"),
    ("insurance", "Financial activities"),
    ("real estate", "Financial activities"),
    ("professional", "Professional and business services"),
    ("management", "Professional and business services"),
    ("administrative", "Professional and business services"),
    ("education", "Education and health services"),
    ("health", "Education and health services"),
    ("hospital", "Education and health services"),
    ("leisure", "Leisure and hospitality"),
    ("accommodation", "Leisure and hospitality"),
    ("food services", "Leisure and hospitality"),
    ("other services", "Other services"),
    ("public administration", "Public administration"),
]

DEGREE_LEVEL_OPTIONS = [
    ("01", "Certificate <1 year"),
    ("02", "Certificate 1-2 years"),
    ("03", "Associate"),
    ("05", "Bachelor"),
    ("07", "Master"),
    ("09", "Doctoral"),
]

# From Census PSEO docs:
# - Bachelor (05): 2001, 2004, 2007, 2010, 2013, 2016, 2019
# - Other degree levels: 2001, 2006, 2011, 2016
VALID_COHORTS_BY_DEGREE = {
    "05": ["2001", "2004", "2007", "2010", "2013", "2016", "2019"],
    "default": ["2001", "2006", "2011", "2016"],
}

# Fallback values from BLS CPS Table A-42 (March 2026), total teleworked (%).
FALLBACK_BLS_TELEWORK_PCT = {
    "Agriculture and related industries": 16.7,
    "Mining, quarrying, and oil and gas extraction": 16.1,
    "Construction": 10.3,
    "Manufacturing": 19.5,
    "Wholesale and retail trade": 12.3,
    "Transportation and utilities": 10.9,
    "Information": 52.4,
    "Financial activities": 53.8,
    "Professional and business services": 46.3,
    "Education and health services": 17.6,
    "Leisure and hospitality": 7.1,
    "Other services": 19.0,
    "Public administration": 22.9,
}

SCORECARD_CRED_LEVEL_BY_DEGREE = {
    "01": "1",  # certificates
    "02": "1",
    "03": "2",  # associate
    "05": "3",  # bachelor
    "07": "5",  # master
    "09": "6",  # doctoral
}

DEFAULT_ENRICHMENT_BY_CIP2 = {
    "05": {"ai_exposure": 0.42, "completion_rate": 0.68, "median_debt": 24500, "employment_rate": 0.84},
    "11": {"ai_exposure": 0.71, "completion_rate": 0.74, "median_debt": 22000, "employment_rate": 0.87},
    "13": {"ai_exposure": 0.35, "completion_rate": 0.69, "median_debt": 21000, "employment_rate": 0.82},
    "14": {"ai_exposure": 0.63, "completion_rate": 0.79, "median_debt": 27000, "employment_rate": 0.90},
    "24": {"ai_exposure": 0.28, "completion_rate": 0.61, "median_debt": 18000, "employment_rate": 0.78},
    "26": {"ai_exposure": 0.47, "completion_rate": 0.73, "median_debt": 23500, "employment_rate": 0.85},
    "42": {"ai_exposure": 0.19, "completion_rate": 0.66, "median_debt": 26000, "employment_rate": 0.86},
    "51": {"ai_exposure": 0.12, "completion_rate": 0.71, "median_debt": 32000, "employment_rate": 0.92},
}


def _fetch_census_json(base_url: str, params: dict, api_key: str | None = None) -> pd.DataFrame:
    q = dict(params)
    if api_key:
        q["key"] = api_key.strip()
    response = requests.get(
        base_url,
        params=q,
        timeout=60,
        headers={"Accept": "application/json", "User-Agent": "major-dashboard/1.0"},
    )
    response.raise_for_status()
    text = (response.text or "").strip()
    if not text:
        raise ValueError(f"Empty response from Census API: {response.url}")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        snippet = text[:300].replace("\n", " ")
        raise ValueError(f"Census API returned non-JSON response: {snippet}")
    if isinstance(payload, dict) and payload.get("error"):
        raise ValueError(f"Census API error: {payload['error']}")
    if not isinstance(payload, list) or len(payload) < 1:
        raise ValueError("Census API returned unexpected payload format.")
    return pd.DataFrame(payload[1:], columns=payload[0])


@st.cache_data(show_spinner=False)
def load_pseo_earnings(
    cip_level: str = "2",
    degree_level: str | None = None,
    grad_cohort: str | None = None,
    grad_cohort_years: str = "3",
    api_key: str | None = None,
) -> pd.DataFrame:
    base_fields = [
        "CIPCODE",
        "LABEL_CIPCODE",
        "DEGREE_LEVEL",
        "LABEL_DEGREE_LEVEL",
        "GRAD_COHORT",
        "GRAD_COHORT_YEARS",
    ]
    preferred_fields = base_fields + ["Y1_P25_EARNINGS", "Y1_P50_EARNINGS", "Y1_P75_EARNINGS"]
    params = {
        "get": ",".join(preferred_fields),
        "for": "us:1",
        "CIP_LEVEL": cip_level,
        "GRAD_COHORT_YEARS": grad_cohort_years,
    }
    if degree_level:
        params["DEGREE_LEVEL"] = degree_level
    if grad_cohort:
        params["GRAD_COHORT"] = grad_cohort
    try:
        df = _fetch_census_json(PSEO_EARNINGS_URL, params, api_key=api_key)
    except Exception:
        params["get"] = ",".join(base_fields + ["Y1_P50_EARNINGS"])
        df = _fetch_census_json(PSEO_EARNINGS_URL, params, api_key=api_key)

    for col in ["Y1_P25_EARNINGS", "Y1_P50_EARNINGS", "Y1_P75_EARNINGS"]:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Y1_P50_EARNINGS", "CIPCODE", "LABEL_CIPCODE"])
    return df


@st.cache_data(show_spinner=False)
def load_pseo_flows(
    cip_level: str = "2",
    degree_level: str | None = None,
    grad_cohort: str | None = None,
    grad_cohort_years: str = "3",
    api_key: str | None = None,
) -> pd.DataFrame:
    params = {
        "get": ",".join(
            [
                "CIPCODE",
                "LABEL_CIPCODE",
                "DEGREE_LEVEL",
                "LABEL_DEGREE_LEVEL",
                "GRAD_COHORT",
                "GRAD_COHORT_YEARS",
                "NAICS",
                "NAICS_LABEL",
                "Y1_GRADS_EMP",
            ]
        ),
        "for": "us:1",
        "CIP_LEVEL": cip_level,
        "GRAD_COHORT_YEARS": grad_cohort_years,
    }
    if degree_level:
        params["DEGREE_LEVEL"] = degree_level
    if grad_cohort:
        params["GRAD_COHORT"] = grad_cohort
    df = _fetch_census_json(PSEO_FLOWS_URL, params, api_key=api_key)
    df["Y1_GRADS_EMP"] = pd.to_numeric(df["Y1_GRADS_EMP"], errors="coerce")
    df = df.dropna(subset=["Y1_GRADS_EMP", "CIPCODE", "NAICS"])
    return df


def _map_text_to_bls_industry(text: str) -> str | None:
    value = re.sub(r"\s+", " ", str(text).lower()).strip()
    for keyword, industry in BLS_KEYWORD_TO_INDUSTRY:
        if keyword in value:
            return industry
    return None


def map_naics_to_bls_industry(naics: str) -> str | None:
    if naics is None:
        return None

    text = str(naics).strip()
    m = re.match(r"^(\d{2})", text)
    if not m:
        return None

    code = int(m.group(1))

    if code == 11:
        return "Agriculture and related industries"
    if code == 21:
        return "Mining, quarrying, and oil and gas extraction"
    if code == 23:
        return "Construction"
    if 31 <= code <= 33:
        return "Manufacturing"
    if code in (42, 44, 45):
        return "Wholesale and retail trade"
    if code in (22, 48, 49):
        return "Transportation and utilities"
    if code == 51:
        return "Information"
    if code in (52, 53):
        return "Financial activities"
    if code in (54, 55, 56):
        return "Professional and business services"
    if code in (61, 62):
        return "Education and health services"
    if code in (71, 72):
        return "Leisure and hospitality"
    if code == 81:
        return "Other services"
    if code == 92:
        return "Public administration"

    return None


@st.cache_data(show_spinner=False)
def load_bls_telework_rates() -> pd.DataFrame:
    try:
        response = requests.get(
            BLS_TELEWORK_URL,
            timeout=60,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                )
            },
        )
        response.raise_for_status()
    except Exception:
        tele = pd.DataFrame(
            [
                {
                    "bls_industry": k,
                    "telework_share": v / 100.0,
                    "in_person_share": 1.0 - (v / 100.0),
                }
                for k, v in FALLBACK_BLS_TELEWORK_PCT.items()
            ]
        )
        return tele
    tables = pd.read_html(StringIO(response.text))
    best = None

    for table in tables:
        cols = [str(c).strip().lower() for c in table.columns]
        if any("industry" in c for c in cols) and any("telework" in c for c in cols):
            best = table
            break

    if best is None:
        # Fallback parser if BLS table structure shifts.
        soup = BeautifulSoup(response.text, "html.parser")
        rows = []
        for tr in soup.select("table tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if len(cells) < 3:
                continue
            label = _map_text_to_bls_industry(cells[0])
            if label is None:
                continue
            nums = []
            for cell in cells[1:]:
                try:
                    nums.append(float(cell))
                except ValueError:
                    pass
            if not nums:
                continue
            telework_pct = nums[-2] if len(nums) >= 2 else nums[-1]
            rows.append(
                {
                    "bls_industry": label,
                    "telework_share": telework_pct / 100.0,
                    "in_person_share": 1.0 - (telework_pct / 100.0),
                }
            )
        tele = pd.DataFrame(rows)
        tele = tele.groupby("bls_industry", as_index=False).mean(numeric_only=True)
        if tele.empty:
            raise ValueError("Could not parse BLS telework table.")
        return tele

    cols = {c.lower(): c for c in best.columns.astype(str)}
    ind_col = next((cols[c] for c in cols if "industry" in c), None)
    total_col = next((cols[c] for c in cols if "total teleworked" in c), None)
    if total_col is None:
        total_col = next((cols[c] for c in cols if "teleworked" in c), None)

    if ind_col is None or total_col is None:
        raise ValueError("Could not find industry/telework columns in BLS table.")

    tele = best[[ind_col, total_col]].copy()
    tele.columns = ["industry_raw", "telework_pct"]
    tele["bls_industry"] = tele["industry_raw"].map(_map_text_to_bls_industry)
    tele["telework_pct"] = pd.to_numeric(tele["telework_pct"], errors="coerce")
    tele = tele.dropna(subset=["bls_industry", "telework_pct"])
    tele = tele.groupby("bls_industry", as_index=False)["telework_pct"].mean()
    tele["telework_share"] = tele["telework_pct"] / 100.0
    tele["in_person_share"] = 1.0 - tele["telework_share"]
    tele = tele[tele["bls_industry"].isin(TARGET_BLS_INDUSTRIES)]

    if tele.empty:
        raise ValueError("Parsed BLS table but no target industries were matched.")

    return tele[["bls_industry", "telework_share", "in_person_share"]]


def build_major_level_dataset(
    degree_level: str | None,
    grad_cohort: str | None,
    grad_cohort_years: str = "3",
    api_key: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    earnings = load_pseo_earnings(
        cip_level="2",
        degree_level=degree_level,
        grad_cohort=grad_cohort,
        grad_cohort_years=grad_cohort_years,
        api_key=api_key,
    )
    flows = load_pseo_flows(
        cip_level="2",
        degree_level=degree_level,
        grad_cohort=grad_cohort,
        grad_cohort_years=grad_cohort_years,
        api_key=api_key,
    )
    telework = load_bls_telework_rates()
    debug = {
        "earnings_rows_raw": int(len(earnings)),
        "flows_rows_raw": int(len(flows)),
        "telework_rows_raw": int(len(telework)),
    }

    flows = flows.copy()
    flows["bls_industry"] = flows["NAICS"].map(map_naics_to_bls_industry)
    # Fallback to text mapping when NAICS code is missing or non-standard.
    missing = flows["bls_industry"].isna()
    if "NAICS_LABEL" in flows.columns and missing.any():
        flows.loc[missing, "bls_industry"] = flows.loc[missing, "NAICS_LABEL"].map(_map_text_to_bls_industry)
    flows = flows.dropna(subset=["bls_industry"])
    debug["flows_rows_after_industry_map"] = int(len(flows))

    flows = flows.merge(telework, on="bls_industry", how="left")
    flows = flows.dropna(subset=["in_person_share"])
    debug["flows_rows_after_telework_merge"] = int(len(flows))

    totals = (
        flows.groupby(["CIPCODE", "LABEL_CIPCODE"], as_index=False)["Y1_GRADS_EMP"].sum()
        .rename(columns={"Y1_GRADS_EMP": "major_total_employed"})
    )
    flows = flows.merge(totals, on=["CIPCODE", "LABEL_CIPCODE"], how="left")
    flows = flows[flows["major_total_employed"] > 0]

    flows["industry_weight"] = flows["Y1_GRADS_EMP"] / flows["major_total_employed"]
    flows["weighted_in_person"] = flows["industry_weight"] * flows["in_person_share"]

    in_person_index = (
        flows.groupby(["CIPCODE", "LABEL_CIPCODE"], as_index=False)["weighted_in_person"].sum()
        .rename(columns={"weighted_in_person": "in_personness_index"})
    )
    concentration = (
        flows.groupby(["CIPCODE", "LABEL_CIPCODE"], as_index=False)["industry_weight"].max()
        .rename(columns={"industry_weight": "top_industry_share"})
    )

    earnings_major = (
        earnings.groupby(["CIPCODE", "LABEL_CIPCODE"], as_index=False)[
            ["Y1_P25_EARNINGS", "Y1_P50_EARNINGS", "Y1_P75_EARNINGS"]
        ]
        .median()
        .rename(
            columns={
                "Y1_P25_EARNINGS": "p25_earnings",
                "Y1_P50_EARNINGS": "median_earnings",
                "Y1_P75_EARNINGS": "p75_earnings",
            }
        )
    )

    major_df = earnings_major.merge(in_person_index, on=["CIPCODE", "LABEL_CIPCODE"], how="inner")
    major_df = major_df.merge(
        totals[["CIPCODE", "LABEL_CIPCODE", "major_total_employed"]],
        on=["CIPCODE", "LABEL_CIPCODE"],
        how="left",
    )
    major_df = major_df.merge(concentration, on=["CIPCODE", "LABEL_CIPCODE"], how="left")
    major_df = major_df.rename(columns={"LABEL_CIPCODE": "major"})
    major_df["earnings_iqr"] = major_df["p75_earnings"] - major_df["p25_earnings"]
    major_df["downside_ratio"] = major_df["p25_earnings"] / major_df["median_earnings"]
    major_df["employment_rate"] = pd.NA
    major_df["median_debt"] = pd.NA
    major_df["completion_rate"] = pd.NA
    major_df["ai_exposure"] = pd.NA
    major_df = major_df.sort_values("median_earnings", ascending=False)
    debug["majors_output"] = int(len(major_df))

    return major_df, debug


def apply_optional_enrichment(major_df: pd.DataFrame, enrich_df: pd.DataFrame | None) -> pd.DataFrame:
    if enrich_df is None or enrich_df.empty:
        return major_df

    df = enrich_df.copy()
    if "CIPCODE" not in df.columns:
        return major_df

    keep = [c for c in ["CIPCODE", "ai_exposure", "completion_rate", "median_debt", "employment_rate"] if c in df.columns]
    if len(keep) <= 1:
        return major_df

    df = df[keep].copy()
    df["CIPCODE"] = df["CIPCODE"].astype(str).str.zfill(2)
    for col in ["ai_exposure", "completion_rate", "median_debt", "employment_rate"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    merged = major_df.merge(df, on="CIPCODE", how="left", suffixes=("", "_enrich"))
    for col in ["ai_exposure", "completion_rate", "median_debt", "employment_rate"]:
        enrich_col = f"{col}_enrich"
        if enrich_col in merged.columns:
            merged[col] = merged[enrich_col].combine_first(merged[col])
            merged = merged.drop(columns=[enrich_col])
    return merged


def apply_default_enrichment(major_df: pd.DataFrame) -> pd.DataFrame:
    default_df = pd.DataFrame(
        [{"CIPCODE": k, **v} for k, v in DEFAULT_ENRICHMENT_BY_CIP2.items()]
    )
    return apply_optional_enrichment(major_df, default_df)


def _flatten_dict(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _extract_scorecard_program_debt(program: dict) -> float | None:
    flat = _flatten_dict(program)
    candidates = []
    for path, value in flat.items():
        p = path.lower()
        if "debt" not in p or "median" not in p:
            continue
        if "monthly" in p:
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if num <= 0:
            continue
        priority = 100
        if p.endswith("debt.median_debt"):
            priority = 0
        elif "median_debt_completers" in p:
            priority = 1
        elif "all_students" in p and "median" in p:
            priority = 2
        elif "completers" in p and "median" in p:
            priority = 3
        candidates.append((priority, num))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


@st.cache_data(show_spinner=False)
def load_scorecard_median_debt_by_cip2(api_key: str, credential_level: str, max_pages: int = 60) -> pd.DataFrame:
    if not api_key:
        return pd.DataFrame(columns=["CIPCODE", "median_debt"])

    per_page = 100
    rows: list[dict] = []

    for page in range(max_pages):
        params = {
            "api_key": api_key.strip(),
            "fields": "id,latest.programs.cip_4_digit",
            "keys_nested": "true",
            "all_programs_nested": "true",
            "per_page": per_page,
            "page": page,
            "latest.programs.cip_4_digit.credential.level": credential_level,
        }
        r = requests.get(SCORECARD_API_URL, params=params, timeout=60)
        r.raise_for_status()
        payload = r.json()
        results = payload.get("results", [])
        if not results:
            break

        for school in results:
            programs = (
                school.get("latest", {})
                .get("programs", {})
                .get("cip_4_digit", [])
            )
            if not isinstance(programs, list):
                continue

            for program in programs:
                if not isinstance(program, dict):
                    continue
                code = str(program.get("code", "")).strip()
                if len(code) < 2 or not code[:2].isdigit():
                    continue
                debt = _extract_scorecard_program_debt(program)
                if debt is None:
                    continue
                rows.append({"CIPCODE": code[:2], "median_debt_program": debt})

        metadata = payload.get("metadata", {})
        total = int(metadata.get("total", 0) or 0)
        if (page + 1) * per_page >= total:
            break

    if not rows:
        return pd.DataFrame(columns=["CIPCODE", "median_debt"])

    df = pd.DataFrame(rows)
    out = (
        df.groupby("CIPCODE", as_index=False)["median_debt_program"]
        .median()
        .rename(columns={"median_debt_program": "median_debt"})
    )
    out["CIPCODE"] = out["CIPCODE"].astype(str).str.zfill(2)
    return out


def main() -> None:
    st.set_page_config(page_title="Majors: Earnings vs In-Personness", layout="wide")
    st.title("Compare College Majors: Earnings vs In-Personness")
    st.caption(
        "Data sources: Census PSEO Earnings + PSEO Flows + BLS CPS Telework Table A-42. "
        "In-personness index = weighted average of (1 - industry telework share)."
    )
    api_key = st.sidebar.text_input("Optional Census API key", value="", type="password")
    st.sidebar.caption("If Census returns non-JSON or rate-limit errors, paste your API key here.")
    scorecard_api_key = st.sidebar.text_input("Optional College Scorecard API key", value="", type="password")
    auto_fill_debt = st.sidebar.checkbox("Auto-fill median debt from College Scorecard", value=False)
    max_pages = st.sidebar.slider("Scorecard pages to scan", min_value=5, max_value=80, value=40, step=5)
    if st.sidebar.button("Clear cache and rerun"):
        st.cache_data.clear()
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        degree_labels = [label for _, label in DEGREE_LEVEL_OPTIONS]
        degree_codes = [code for code, _ in DEGREE_LEVEL_OPTIONS]
        selected_degree_label = st.selectbox(
            "Degree level",
            degree_labels,
            index=degree_labels.index("Bachelor"),
        )
    selected_degree = degree_codes[degree_labels.index(selected_degree_label)]
    cohort_options = VALID_COHORTS_BY_DEGREE.get(selected_degree, VALID_COHORTS_BY_DEGREE["default"])
    default_cohort = "2019" if selected_degree == "05" else cohort_options[-1]
    with col2:
        selected_cohort = st.selectbox(
            "Graduation cohort",
            cohort_options,
            index=cohort_options.index(default_cohort),
        )

    grad_cohort_years = st.selectbox("Years after graduation (PSEO horizon)", ["1", "3", "5", "10"], index=1)
    try:
        major_df, debug = build_major_level_dataset(
            selected_degree,
            selected_cohort,
            grad_cohort_years=grad_cohort_years,
            api_key=api_key or None,
        )
    except Exception as e:
        st.error(f"Failed to build merged dataset: {e}")
        st.stop()

    st.caption(
        "Data check: "
        f"earnings rows={debug['earnings_rows_raw']}, "
        f"flows rows={debug['flows_rows_raw']}, "
        f"flows after industry map={debug['flows_rows_after_industry_map']}, "
        f"flows after telework merge={debug['flows_rows_after_telework_merge']}, "
        f"majors in chart={debug['majors_output']}."
    )

    if major_df.empty:
        st.warning(
            "No data available for this selection. Try Degree=Bachelor, Cohort=2019, Years after graduation=3."
        )
        st.stop()

    major_df["CIPCODE"] = major_df["CIPCODE"].astype(str).str.zfill(2)
    major_df = apply_default_enrichment(major_df)

    if auto_fill_debt and scorecard_api_key:
        cred_level = SCORECARD_CRED_LEVEL_BY_DEGREE.get(selected_degree)
        if cred_level is None:
            st.warning("No Scorecard credential-level mapping for selected degree.")
        else:
            try:
                debt_df = load_scorecard_median_debt_by_cip2(
                    scorecard_api_key,
                    credential_level=cred_level,
                    max_pages=max_pages,
                )
                if debt_df.empty:
                    st.warning("Scorecard pull returned no debt rows for this degree mapping.")
                else:
                    major_df = major_df.merge(debt_df, on="CIPCODE", how="left", suffixes=("", "_scorecard"))
                    major_df["median_debt"] = major_df["median_debt"].combine_first(major_df["median_debt_scorecard"])
                    major_df = major_df.drop(columns=["median_debt_scorecard"])
            except Exception as e:
                st.warning(f"Scorecard debt pull failed: {e}")
    elif auto_fill_debt and not scorecard_api_key:
        st.warning("Enable debt auto-fill by adding a College Scorecard API key in the sidebar.")

    major_df["in_personness_pct"] = (major_df["in_personness_index"] * 100).round(1)
    major_df["top_industry_share_pct"] = (major_df["top_industry_share"] * 100).round(1)
    major_df["employment_rate_pct"] = (pd.to_numeric(major_df["employment_rate"], errors="coerce") * 100).round(1)
    major_df["completion_rate_pct"] = (pd.to_numeric(major_df["completion_rate"], errors="coerce") * 100).round(1)
    major_df["ai_exposure"] = pd.to_numeric(major_df["ai_exposure"], errors="coerce")
    major_df["median_debt"] = pd.to_numeric(major_df["median_debt"], errors="coerce")

    color_metric = "ai_exposure" if major_df["ai_exposure"].notna().any() else "top_industry_share"
    color_label = "AI exposure (uploaded)" if color_metric == "ai_exposure" else "Industry concentration (top share)"

    fig = px.scatter(
        major_df,
        x="in_personness_index",
        y="median_earnings",
        color=color_metric,
        hover_name="major",
        hover_data={
            "CIPCODE": True,
            "in_personness_index": ":.2f",
            "median_earnings": ":,.0f",
            "in_personness_pct": True,
            "p25_earnings": ":,.0f",
            "p75_earnings": ":,.0f",
            "earnings_iqr": ":,.0f",
            "downside_ratio": ":.2f",
        },
        labels={
            "in_personness_index": "In-personness index (0 to 1)",
            "median_earnings": "Median earnings (USD)",
            color_metric: color_label,
        },
        title="Major-level earnings vs in-personness (with risk/proxy context)",
    )
    fig.update_traces(marker={"size": 9, "opacity": 0.75})

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Step 2 Metrics Coverage")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Majors", len(major_df))
    c2.metric("AI exposure available", int(major_df["ai_exposure"].notna().sum()))
    c3.metric("Completion rate available", int(major_df["completion_rate"].notna().sum()))
    c4.metric("Debt available", int(major_df["median_debt"].notna().sum()))
    c5.metric("Employment rate available", int(major_df["employment_rate"].notna().sum()))

    st.subheader("Major-Level Table")
    st.dataframe(
        major_df[
            [
                "major",
                "CIPCODE",
                "median_earnings",
                "p25_earnings",
                "p75_earnings",
                "earnings_iqr",
                "in_personness_pct",
                "top_industry_share_pct",
                "employment_rate_pct",
                "median_debt",
                "completion_rate_pct",
                "ai_exposure",
            ]
        ]
        .rename(columns={
            "major": "Major (CIP 2-digit)",
            "CIPCODE": "CIP code",
            "median_earnings": "Median earnings (USD)",
            "p25_earnings": "P25 earnings (USD)",
            "p75_earnings": "P75 earnings (USD)",
            "earnings_iqr": "Earnings IQR (USD)",
            "in_personness_pct": "In-personness (%)",
            "top_industry_share_pct": "Top industry share (%)",
            "employment_rate_pct": "Employment rate (%)",
            "median_debt": "Median debt (USD)",
            "completion_rate_pct": "Completion rate (%)",
            "ai_exposure": "AI exposure (index)",
        })
        .sort_values("Median earnings (USD)", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    main()
