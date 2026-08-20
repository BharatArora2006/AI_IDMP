
import os, json, re, sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st
from groq import Groq

from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing from .env")
    st.stop()

if not GROQ_MODEL:
    st.error("GROQ_MODEL is missing from .env")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from groq import Groq
except Exception:
    Groq = None

DB_PATH = "investment_mvp.db"

STANDARD_FIELDS = [
    "portfolio_id", "as_of_date", "security_type", "security_name",
    "isin", "ticker", "quantity", "market_price", "market_value", "currency"
]

DEMO_ROWS = [
    ["FUND-001","2026-08-20","Equity","Apple Inc","US0378331005","AAPL",-10000,210,2100000,"USD"],
    ["FUND-001","2026-08-20","Equity","Microsoft Corp","US5949181045","MSFT",5000,480,2400000,"USD"],
    ["FUND-001","2026-08-20","Bond","US Treasury 4% 2034","US91282CGM73","",50000,100,5000000,"USD"],
    ["FUND-001","2026-08-20","ETF","Vanguard S&P 500 ETF","US9229083632","VOO",8000,540,4320000,"USD"],
    ["FUND-002","2026-08-20","Equity","Apple Inc","US0378331005","AAPL",7500,210,1575000,"USD"],
]

def db():
    return sqlite3.connect(DB_PATH)

def init_db():
    con = db()
    con.execute("""CREATE TABLE IF NOT EXISTS holdings (
        portfolio_id TEXT, as_of_date TEXT, security_type TEXT,
        security_name TEXT, isin TEXT, ticker TEXT, quantity REAL,
        market_price REAL, market_value REAL, currency TEXT
    )""")
    if con.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0:
        con.executemany("INSERT INTO holdings VALUES (?,?,?,?,?,?,?,?,?,?)", DEMO_ROWS)
    con.commit(); con.close()

def llm_client():
    key = os.getenv("GROQ_API_KEY")
    if Groq and key:
        return Groq(api_key=key)
    return None

def call_llm(system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content

    except Exception as e:
        st.error(f"Groq API Error: {type(e).__name__}")
        st.error(str(e))
        raise

def heuristic_mapping(columns):
    mapping = {}
    aliases = {
        "portfolio_id":["portfolio","fund","fund_id","portfolio_id"],
        "as_of_date":["date","as_of_date","valuation_date","report_date"],
        "security_type":["asset_type","security_type","instrument_type","type"],
        "security_name":["security","security_name","instrument","name"],
        "isin":["isin","security_id","security_identifier"],
        "ticker":["ticker","symbol"],
        "quantity":["qty","quantity","units","shares"],
        "market_price":["price","market_price","current_price","nav"],
        "market_value":["market_value","market value","value","mv"],
        "currency":["currency","ccy","curr"]
    }
    for c in columns:
        cl = str(c).lower().strip()
        best = None
        for target, words in aliases.items():
            if cl in words or any(w in cl for w in words if len(w) > 3):
                best = target; break
        mapping[c] = best
    return mapping

def ai_mapping(columns):
    prompt = f"""Map these incoming investment-data columns to the standard fields.
Standard fields: {STANDARD_FIELDS}
Incoming columns: {list(columns)}
Return ONLY valid JSON object where each incoming column maps to one standard field or null."""
    result = call_llm("You are a financial data mapping assistant. Be conservative and never invent fields.", prompt)
    if result:
        try: return json.loads(result)
        except Exception: pass
    return heuristic_mapping(columns)

def extract_pdf(file):
    if not PdfReader:
        return ""
    reader = PdfReader(file)
    return "\n".join((p.extract_text() or "") for p in reader.pages)

def ai_extract_unstructured(text):
    prompt = f"""Extract investment holdings from this document.
Return ONLY JSON with a 'holdings' array. Each holding may contain:
security_name, isin, ticker, security_type, quantity, market_price, market_value, currency, portfolio_id, as_of_date.
Use null where unavailable. Do not invent values.

DOCUMENT:
{text[:18000]}"""
    result = call_llm("You extract structured financial data from semi-structured documents. Accuracy is more important than completeness.", prompt)
    if result:
        try: return json.loads(result)
        except Exception: pass

    # Demo fallback for a sample statement
    rows = []
    for line in text.splitlines():
        m = re.search(r"(Apple|Microsoft|US Treasury).*(\d[\d,]*)\s+\$?([\d,]+(?:\.\d+)?)", line, re.I)
        if m:
            rows.append({"security_name":m.group(1), "quantity":float(m.group(2).replace(",","")),
                         "market_value":float(m.group(3).replace(",","")), "currency":"USD"})
    return {"holdings": rows}

def run_dq(df):
    issues = []
    required = ["portfolio_id","security_name","quantity","currency"]
    for col in required:
        if col in df.columns:
            bad = df[col].isna() | (df[col].astype(str).str.strip()=="")
            if bad.any(): issues.append({"severity":"HIGH","rule":f"Mandatory field: {col}","count":int(bad.sum())})
    if "quantity" in df.columns:
        bad = pd.to_numeric(df["quantity"], errors="coerce") < 0
        if bad.any(): issues.append({"severity":"HIGH","rule":"Quantity cannot be negative","count":int(bad.sum())})
    if "isin" in df.columns:
        bad = df["isin"].notna() & (df["isin"].astype(str).str.len()!=12)
        if bad.any(): issues.append({"severity":"MEDIUM","rule":"ISIN should contain 12 characters","count":int(bad.sum())})
    dup_cols = [c for c in ["portfolio_id","isin","as_of_date"] if c in df.columns]
    if len(dup_cols) == 3:
        dup = df.duplicated(dup_cols, keep=False)
        if dup.any(): issues.append({"severity":"MEDIUM","rule":"Duplicate portfolio/security/date records","count":int(dup.sum())})
    return pd.DataFrame(issues)

def text_to_sql(question):
    schema = "holdings(portfolio_id, as_of_date, security_type, security_name, isin, ticker, quantity, market_price, market_value, currency)"
    prompt = f"""Generate ONE safe SQLite SELECT query for this schema: {schema}
User question: {question}
Return only SQL. No markdown. Never INSERT, UPDATE, DELETE, DROP, ALTER."""
    result = call_llm("You are a SQL analyst for investment holdings. Use only the supplied schema.", prompt)
    if result:
        sql = result.strip().replace("```sql","").replace("```","").strip()
        if re.match(r"(?is)^select\b", sql):
            return sql
    q = question.lower()
    if "apple" in q:
        return "SELECT * FROM holdings WHERE lower(security_name) LIKE '%apple%';"
    if "top" in q and "market" in q:
        return "SELECT security_name, SUM(market_value) AS total_market_value FROM holdings GROUP BY security_name ORDER BY total_market_value DESC LIMIT 10;"
    if "equity" in q:
        return "SELECT * FROM holdings WHERE lower(security_type)='equity';"
    return "SELECT * FROM holdings LIMIT 20;"

# ============================================================
# UI - INVESTIQ
# ============================================================

init_db()

st.set_page_config(
    page_title="InvestIQ | Investment Data Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------------------


st.markdown("""
<style>

    /* ---------- GLOBAL ---------- */

    .stApp {
        background-color: #f6f8fb;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }


    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    .sidebar-logo {
        font-size: 25px;
        font-weight: 800;
        color: white;
        margin-bottom: 2px;
    }

    .sidebar-subtitle {
        font-size: 12px;
        color: #9ca3af;
        margin-bottom: 28px;
    }

    .nav-section {
        font-size: 11px;
        font-weight: 700;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 22px;
        margin-bottom: 8px;
    }


    /* ---------- HEADER ---------- */

    .top-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 4px 0 20px 0;
    }

    .page-title {
        font-size: 30px;
        font-weight: 800;
        color: #111827;
        margin-bottom: 2px;
    }

    .page-subtitle {
        color: #6b7280;
        font-size: 14px;
    }

    .environment-badge {
        display: inline-block;
        padding: 7px 13px;
        border-radius: 20px;
        background-color: #ecfdf5;
        color: #047857;
        font-size: 12px;
        font-weight: 700;
        border: 1px solid #a7f3d0;
    }


    /* ---------- KPI CARDS ---------- */

    .kpi-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }

    .kpi-label {
        font-size: 13px;
        color: #6b7280;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .kpi-value {
        font-size: 29px;
        font-weight: 800;
        color: #111827;
    }

    .kpi-description {
        font-size: 12px;
        color: #9ca3af;
        margin-top: 5px;
    }


    /* ---------- SECTION HEADINGS ---------- */

    .section-title {
        font-size: 21px;
        font-weight: 750;
        color: #111827;
        margin-top: 30px;
        margin-bottom: 5px;
    }

    .section-description {
        color: #6b7280;
        font-size: 13px;
        margin-bottom: 18px;
    }


    /* ---------- AI CARDS ---------- */

    .ai-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 22px;
        min-height: 190px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.03);
        margin-bottom: 10px;
    }

    .ai-icon {
        font-size: 27px;
        margin-bottom: 10px;
    }

    .ai-title {
        font-size: 17px;
        font-weight: 750;
        color: #111827;
        margin-bottom: 8px;
    }

    .ai-description {
        font-size: 13px;
        line-height: 1.55;
        color: #6b7280;
    }

    .ai-tag {
        display: inline-block;
        margin-top: 14px;
        padding: 4px 9px;
        border-radius: 5px;
        background-color: #f3f4f6;
        color: #4b5563;
        font-size: 11px;
        font-weight: 600;
    }


    /* ---------- WORKFLOW ---------- */

    .workflow-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 22px;
        margin-top: 10px;
    }

    .workflow-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        width: 100%;
    }

    .workflow-step {
        text-align: center;
        padding: 10px;
        min-width: 120px;
    }

    .workflow-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background-color: #111827;
        color: white;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .workflow-title {
        font-weight: 700;
        font-size: 13px;
        color: #111827;
    }

    .workflow-text {
        font-size: 11px;
        color: #6b7280;
        margin-top: 3px;
    }

    .workflow-arrow {
        color: #9ca3af;
        font-size: 22px;
        font-weight: 600;
        padding: 0 8px;
    }


    /* ---------- STATUS ---------- */

    .status-success {
        padding: 12px 15px;
        border-radius: 8px;
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #047857;
        font-size: 13px;
        font-weight: 600;
    }

    .status-warning {
        padding: 12px 15px;
        border-radius: 8px;
        background: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
        font-size: 13px;
        font-weight: 600;
    }

    .status-danger {
        padding: 12px 15px;
        border-radius: 8px;
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #b91c1c;
        font-size: 13px;
        font-weight: 600;
    }


    /* ---------- SQL ---------- */

    .sql-title {
        font-size: 14px;
        font-weight: 700;
        color: #374151;
        margin-bottom: 5px;
    }


    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 11px;
        padding-top: 40px;
    }



</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# DATABASE METRICS
# ------------------------------------------------------------

def get_dashboard_metrics():

    con = db()

    holdings_count = con.execute(
        "SELECT COUNT(*) FROM holdings"
    ).fetchone()[0]

    portfolio_count = con.execute(
        "SELECT COUNT(DISTINCT portfolio_id) FROM holdings"
    ).fetchone()[0]

    security_count = con.execute(
        "SELECT COUNT(DISTINCT security_name) FROM holdings"
    ).fetchone()[0]

    issue_count = 0

    quantity_issues = con.execute(
        "SELECT COUNT(*) FROM holdings WHERE quantity < 0"
    ).fetchone()[0]

    issue_count += quantity_issues

    missing_currency = con.execute(
        "SELECT COUNT(*) FROM holdings "
        "WHERE currency IS NULL OR TRIM(currency) = ''"
    ).fetchone()[0]

    issue_count += missing_currency

    con.close()

    return {
        "holdings": holdings_count,
        "portfolios": portfolio_count,
        "securities": security_count,
        "issues": issue_count
    }


metrics = get_dashboard_metrics()


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-logo">InvestIQ</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'AI-Powered Investment Data Management'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nav-section">Workspace</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Ingestion",
            "Holdings",
            "Transactions"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="nav-section">AI Assistants</div>',
        unsafe_allow_html=True
    )

    if st.button("✨ AI Mapping", use_container_width=True):
        st.session_state["active_ai"] = "AI Mapping"
        st.rerun()

    if st.button("📄 Document Intelligence", use_container_width=True):
        st.session_state["active_ai"] = "Document Intelligence"
        st.rerun()

    if st.button("💬 Ask Data", use_container_width=True):
        st.session_state["active_ai"] = "Ask Data"
        st.rerun()

    if st.button("✓ Data Quality", use_container_width=True):
        st.session_state["active_ai"] = "Data Quality"
        st.rerun()

    st.markdown(
        '<div class="nav-section">Administration</div>',
        unsafe_allow_html=True
    )

    admin_page = st.radio(
        "Admin",
        [
            "Settings"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div style="font-size:11px;color:#9ca3af;">'
        'Environment'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div style="font-size:13px;font-weight:700;color:white;">'
        'Demo / MVP'
        '</div>',
        unsafe_allow_html=True
    )


# ------------------------------------------------------------
# PAGE ROUTING
# ------------------------------------------------------------


selected_page = page
active_ai = st.session_state.get("active_ai")

if active_ai:
    selected_page = active_ai

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.markdown(
    """
    <div class="top-header">
        <div>
            <div class="page-title">Investment Data Platform</div>
            <div class="page-subtitle">
                AI-powered investment data ingestion, quality and analytics
            </div>
        </div>
        <div class="environment-badge">
            ● DEMO ENVIRONMENT
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    st.markdown(
        '<div class="section-title">Portfolio Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'A centralized view of investment data processed by the platform.'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Portfolios</div>
                <div class="kpi-value">{metrics['portfolios']}</div>
                <div class="kpi-description">Active portfolios in demo data</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Holdings</div>
                <div class="kpi-value">{metrics['holdings']}</div>
                <div class="kpi-description">Investment positions</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Securities</div>
                <div class="kpi-value">{metrics['securities']}</div>
                <div class="kpi-description">Unique investment instruments</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Data Quality Issues</div>
                <div class="kpi-value">{metrics['issues']}</div>
                <div class="kpi-description">Issues requiring attention</div>
            </div>
            """,
            unsafe_allow_html=True
        )


    st.markdown(
        '<div class="section-title">AI Assistants</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Intelligent capabilities designed to reduce manual investment-data processing.'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            """
            <div class="ai-card">
                <div class="ai-icon">✨</div>
                <div class="ai-title">AI Mapping</div>
                <div class="ai-description">
                    Automatically identify and map incoming source fields
                    to the platform's standardized investment data model.
                </div>
                <div class="ai-tag">STRUCTURED DATA</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open AI Mapping →",
            key="dashboard_mapping",
            use_container_width=True
        ):
            st.session_state["active_ai"] = "AI Mapping"
            st.rerun()

    with c2:

        st.markdown(
            """
            <div class="ai-card">
                <div class="ai-icon">📄</div>
                <div class="ai-title">Document Intelligence</div>
                <div class="ai-description">
                    Extract investment holdings and key data points from
                    PDFs and other semi-structured documents.
                </div>
                <div class="ai-tag">UNSTRUCTURED DATA</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Document Intelligence →",
            key="dashboard_document",
            use_container_width=True
        ):
            st.session_state["active_ai"] = "Document Intelligence"
            st.rerun()

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            """
            <div class="ai-card">
                <div class="ai-icon">💬</div>
                <div class="ai-title">Ask Data</div>
                <div class="ai-description">
                    Ask questions about investment data in natural language
                    and generate SQL automatically.
                </div>
                <div class="ai-tag">TEXT-TO-SQL</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Ask Data →",
            key="dashboard_sql",
            use_container_width=True
        ):
            st.session_state["active_ai"] = "Ask Data"
            st.rerun()

        
    with c2:

        st.markdown(
            """
            <div class="ai-card">
                <div class="ai-icon">✓</div>
                <div class="ai-title">Data Quality Assistant</div>
                <div class="ai-description">
                    Identify data-quality issues and provide explanations
                    to help operations teams resolve them.
                </div>
                <div class="ai-tag">DATA QUALITY</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Data Quality →",
            key="dashboard_dq",
            use_container_width=True
        ):
            st.session_state["active_ai"] = "Data Quality"
            st.rerun()


        # --------------------------------------------------------
    # WORKFLOW
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Investment Data Workflow</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'From source files to trusted investment data and analytics.'
        '</div>',
        unsafe_allow_html=True
    )

    workflow_html = """
    <div class="workflow-card">
        <div class="workflow-container">

            <div class="workflow-step">
                <div class="workflow-number">1</div>
                <div class="workflow-title">Ingest</div>
                <div class="workflow-text">Files &amp; documents</div>
            </div>

            <div class="workflow-arrow">→</div>

            <div class="workflow-step">
                <div class="workflow-number">2</div>
                <div class="workflow-title">Understand</div>
                <div class="workflow-text">AI extraction &amp; mapping</div>
            </div>

            <div class="workflow-arrow">→</div>

            <div class="workflow-step">
                <div class="workflow-number">3</div>
                <div class="workflow-title">Validate</div>
                <div class="workflow-text">Data quality checks</div>
            </div>

            <div class="workflow-arrow">→</div>

            <div class="workflow-step">
                <div class="workflow-number">4</div>
                <div class="workflow-title">Store</div>
                <div class="workflow-text">Investment data model</div>
            </div>

            <div class="workflow-arrow">→</div>

            <div class="workflow-step">
                <div class="workflow-number">5</div>
                <div class="workflow-title">Query</div>
                <div class="workflow-text">Analytics &amp; APIs</div>
            </div>

        </div>
    </div>
    """

    st.html(workflow_html)

# ============================================================
# DATA INGESTION
# ============================================================

if selected_page == "Data Ingestion":

    st.markdown(
        '<div class="section-title">Data Ingestion</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Upload structured investment files for processing.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload investment data",
        type=["csv", "xlsx"],
        key="general_ingestion"
    )

    if uploaded_file:

        df = (
            pd.read_csv(uploaded_file)
            if uploaded_file.name.lower().endswith(".csv")
            else pd.read_excel(uploaded_file)
        )

        st.success(
            f"File uploaded successfully: {uploaded_file.name}"
        )

        st.markdown("### Data Preview")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Next step: use AI Mapping to automatically map these source "
            "fields to the standardized investment data model."
        )


# ============================================================
# HOLDINGS
# ============================================================

if selected_page == "Holdings":

    st.markdown(
        '<div class="section-title">Holdings</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Standardized investment holdings currently available in the demo warehouse.'
        '</div>',
        unsafe_allow_html=True
    )

    con = db()

    holdings_df = pd.read_sql_query(
        "SELECT * FROM holdings",
        con
    )

    con.close()

    st.dataframe(
        holdings_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TRANSACTIONS
# ============================================================

if selected_page == "Transactions":

    st.markdown(
        '<div class="section-title">Transactions</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Transaction management will be introduced in the next MVP phase.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "The current demonstration focuses on investment holdings. "
        "The data model can be extended to transactions."
    )


# ============================================================
# AI MAPPING
# ============================================================

if selected_page == "AI Mapping":

    st.markdown("---")

    st.markdown(
        '<div class="section-title">✨ AI Mapping Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Use AI to understand incoming investment-data fields and map them '
        'to the standardized platform schema.'
        '</div>',
        unsafe_allow_html=True
    )

    f = st.file_uploader(
        "Upload CSV or Excel holdings file",
        type=["csv", "xlsx"],
        key="ai_mapping_file"
    )

    if f:

        df = (
            pd.read_csv(f)
            if f.name.lower().endswith(".csv")
            else pd.read_excel(f)
        )

        st.success(
            f"Investment file detected: {f.name}"
        )

        st.markdown("### Source Data")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        if st.button(
            "✨ Analyze & Map Fields",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "AI is analyzing the source fields..."
            ):

                mapping = ai_mapping(df.columns)

            st.success(
                f"AI analysis completed — {len(mapping)} source fields analyzed."
            )

            st.markdown("### AI Suggested Mapping")

            mapping_rows = []

            for source, target in mapping.items():

                mapping_rows.append({
                    "Source Field": source,
                    "Standard Field": target if target else "Needs Review",
                    "Status": (
                        "✓ Mapped"
                        if target
                        else "⚠ Review Required"
                    )
                })

            mapping_df = pd.DataFrame(mapping_rows)

            st.dataframe(
                mapping_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                """
                <div class="status-warning">
                    AI suggestions should be reviewed and approved before
                    becoming an active production mapping.
                </div>
                """,
                unsafe_allow_html=True
            )

            st.button(
                "✓ Approve Mapping",
                type="primary",
                use_container_width=True,
                key="approve_mapping"
            )


# ============================================================
# DOCUMENT INTELLIGENCE
# ============================================================

if selected_page == "Document Intelligence":

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📄 Document Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Extract structured investment data from unstructured or '
        'semi-structured documents.'
        '</div>',
        unsafe_allow_html=True
    )

    f = st.file_uploader(
        "Upload investment statement",
        type=["pdf"],
        key="document_ai"
    )

    if f:

        st.success(
            f"Document detected: {f.name}"
        )

        text = extract_pdf(f)

        with st.expander("View extracted document text"):

            st.text_area(
                "Document text",
                text[:5000],
                height=220
            )

        if st.button(
            "✨ Extract Investment Data",
            type="primary",
            use_container_width=True,
            key="extract_document"
        ):

            with st.spinner(
                "AI is reading the investment document..."
            ):

                data = ai_extract_unstructured(text)

            holdings = data.get("holdings", [])

            if holdings:

                st.success(
                    f"AI successfully extracted {len(holdings)} holding(s)."
                )

                extracted_df = pd.DataFrame(holdings)

                st.markdown("### Extracted Investment Data")

                st.dataframe(
                    extracted_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(
                    """
                    <div class="status-success">
                        ✓ Extraction completed. Review the extracted data
                        before publishing it into the investment warehouse.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.button(
                    "✓ Review & Publish",
                    type="primary",
                    use_container_width=True,
                    key="publish_document"
                )

            else:

                st.warning(
                    "No holdings were extracted from the document."
                )


# ============================================================
# ASK DATA / TEXT TO SQL
# ============================================================

if selected_page == "Ask Data":

    st.markdown("---")

    st.markdown(
        '<div class="section-title">💬 Ask Your Investment Data</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Ask questions in plain English. The AI converts your question '
        'into SQL and retrieves the relevant investment data.'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # EXAMPLE QUESTIONS
    # --------------------------------------------------------

    if "example_question" not in st.session_state:
        st.session_state["example_question"] = ""

    example_cols = st.columns(3)

    with example_cols[0]:

        if st.button(
            "Show Apple holdings",
            key="example_apple",
            use_container_width=True
        ):
            st.session_state["example_question"] = (
                "Show me all Apple holdings across portfolios"
            )
            st.rerun()

    with example_cols[1]:

        if st.button(
            "Show top holdings",
            key="example_top",
            use_container_width=True
        ):
            st.session_state["example_question"] = (
                "Show the top holdings by market value"
            )
            st.rerun()

    with example_cols[2]:

        if st.button(
            "Show all equities",
            key="example_equity",
            use_container_width=True
        ):
            st.session_state["example_question"] = (
                "Show me all equity holdings"
            )
            st.rerun()


    # --------------------------------------------------------
    # QUESTION
    # --------------------------------------------------------

    example_question = st.session_state.get(
        "example_question",
        ""
    )

    question = st.text_input(
        "What would you like to know?",
        value=example_question,
        key=f"ask_data_input_{example_question}",
        placeholder="Example: Show me all Apple holdings across portfolios"
    )
    # --------------------------------------------------------
    # ASK DATA
    # --------------------------------------------------------

    if st.button(
        "✨ Ask Data",
        type="primary",
        use_container_width=True,
        key="ask_data_execute"
    ):

        if not question.strip():

            st.warning(
                "Please enter a question first."
            )

        else:

            with st.spinner(
                "AI is analyzing your question..."
            ):

                try:

                    sql = text_to_sql(question)

                except Exception as e:

                    st.error(
                        "Unable to generate SQL."
                    )

                    st.exception(e)

                    st.stop()

            # ------------------------------------------------
            # GENERATED SQL
            # ------------------------------------------------

            st.markdown(
                '<div class="sql-title">AI Generated SQL</div>',
                unsafe_allow_html=True
            )

            st.code(
                sql,
                language="sql"
            )

            # ------------------------------------------------
            # EXECUTE SQL
            # ------------------------------------------------

            try:

                con = db()

                result = pd.read_sql_query(
                    sql,
                    con
                )

                con.close()

                st.markdown("### Results")

                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True
                )

                st.success(
                    f"Query completed successfully — "
                    f"{len(result)} record(s) returned."
                )

            except Exception as e:

                st.error(
                    f"Query rejected or failed: {e}"
                )


# ============================================================
# DATA QUALITY
# ============================================================

if selected_page == "Data Quality":

    st.markdown("---")

    st.markdown(
        '<div class="section-title">✓ Data Quality Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Identify data-quality issues before investment data is published.'
        '</div>',
        unsafe_allow_html=True
    )

    con = db()

    dq_df = pd.read_sql_query(
        "SELECT * FROM holdings",
        con
    )

    con.close()

    issues = run_dq(dq_df)

    total_records = len(dq_df)

    if issues.empty:

        valid_records = total_records

    else:

        valid_records = max(
            total_records - int(issues["count"].sum()),
            0
        )

    issue_count = 0 if issues.empty else int(
        issues["count"].sum()
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Records Checked</div>
                <div class="kpi-value">{total_records}</div>
                <div class="kpi-description">Current warehouse sample</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Valid Records</div>
                <div class="kpi-value">{valid_records}</div>
                <div class="kpi-description">Passed current checks</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Issues Detected</div>
                <div class="kpi-value">{issue_count}</div>
                <div class="kpi-description">Requires review</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Validation Results")

    if issues.empty:

        st.markdown(
            """
            <div class="status-success">
                ✓ No data-quality issues detected.
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.dataframe(
            issues,
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            """
            <div class="status-warning">
                Deterministic validation is used as the control layer.
                AI can be added to explain issues and recommend corrective
                actions without replacing the underlying validation rules.
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Current Investment Warehouse")

    st.dataframe(
        dq_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# SETTINGS
# ============================================================

if admin_page == "Settings":

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Settings</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Current MVP configuration.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        f"Groq model configured: {GROQ_MODEL}"
    )

    st.info(
        "Database: SQLite demo warehouse"
    )



# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        InvestIQ • AI-Powered Investment Data Management • MVP Demo
    </div>
    """,
    unsafe_allow_html=True
)

