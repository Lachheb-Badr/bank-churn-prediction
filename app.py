import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path
 
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
)
 
# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #f0f4f8;
}
.section-card {
    background: white;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    margin-bottom: 1rem;
}
.section-title {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a0aec0;
    margin-bottom: 1rem;
}
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    text-align: center;
}
.metric-card .label {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #718096;
    margin-bottom: 0.4rem;
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 800;
    color: #1a2f5e;
}
.metric-card .sub {
    font-size: 0.8rem;
    color: #a0aec0;
    margin-top: 0.2rem;
}
.banner-churn {
    background: linear-gradient(135deg, #fff5f5, #fed7d7);
    border-left: 5px solid #e53e3e;
    border-radius: 10px;
    padding: 1.2rem 1.6rem;
    font-size: 1.15rem;
    font-weight: 700;
    color: #c53030;
    margin-bottom: 1rem;
}
.banner-stay {
    background: linear-gradient(135deg, #f0fff4, #c6f6d5);
    border-left: 5px solid #38a169;
    border-radius: 10px;
    padding: 1.2rem 1.6rem;
    font-size: 1.15rem;
    font-weight: 700;
    color: #276749;
    margin-bottom: 1rem;
}
.stButton > button {
    background: linear-gradient(135deg, #3b6fd4, #1a2f5e) !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 1.5rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
}
</style>
""", unsafe_allow_html=True)
 
 
# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.joblib"
 
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            f"Model not found at `{MODEL_PATH}`. "
            "Please run `python src/train.py` first."
        )
        st.stop()
    return joblib.load(MODEL_PATH)
 
model = load_model()
 
 
# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🏦 Bank Customer Churn Predictor")
st.markdown("Fill in the customer profile below and click **Predict Churn**.")
st.divider()
 
# ── Input form — 3 sections, each with 2 columns ─────────────────────────────
st.markdown('<div class="section-title">👤 Demographics</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    country = st.selectbox("Country", ["France", "Germany", "Spain"])
    age     = st.slider("Age", 18, 100, 40)
with c2:
    gender  = st.selectbox("Gender", ["Male", "Female"])
 
st.divider()
st.markdown('<div class="section-title">💳 Banking Profile</div>', unsafe_allow_html=True)
c3, c4 = st.columns(2)
with c3:
    credit_score    = st.slider("Credit Score", 300, 900, 600)
    products_number = st.selectbox("Number of Products", [1, 2, 3, 4])
    active_member   = 1 if st.selectbox("Active Member", ["Yes", "No"]) == "Yes" else 0
with c4:
    tenure      = st.slider("Tenure (years)", 0, 10, 5)
    credit_card = 1 if st.selectbox("Has Credit Card", ["Yes", "No"]) == "Yes" else 0
 
st.divider()
st.markdown('<div class="section-title">💰 Financials</div>', unsafe_allow_html=True)
c5, c6 = st.columns(2)
with c5:
    balance          = st.number_input("Account Balance (€)", min_value=0.0, value=50000.0, step=1000.0)
with c6:
    estimated_salary = st.number_input("Estimated Salary (€)", min_value=0.0, value=50000.0, step=1000.0)
 
st.divider()
predict_btn = st.button("🔍 Predict Churn")
 
# ── Results ───────────────────────────────────────────────────────────────────
if predict_btn:
    input_data = pd.DataFrame({
        "credit_score":     [credit_score],
        "country":          [country],
        "gender":           [gender],
        "age":              [age],
        "tenure":           [tenure],
        "balance":          [balance],
        "products_number":  [products_number],
        "credit_card":      [credit_card],
        "active_member":    [active_member],
        "estimated_salary": [estimated_salary],
    })
 
    probability = model.predict_proba(input_data)[0][1]
    prediction  = 1 if probability >= 0.5 else 0
    risk_level  = "High" if probability >= 0.7 else ("Medium" if probability >= 0.4 else "Low")
    risk_color  = "#e53e3e" if probability >= 0.7 else ("#d69e2e" if probability >= 0.4 else "#38a169")
 
    st.divider()
 
    # Banner
    if prediction == 1:
        st.markdown(
            '<div class="banner-churn">⚠️ &nbsp; This customer is likely to <strong>churn</strong>.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="banner-stay">✅ &nbsp; This customer is likely to <strong>stay</strong>.</div>',
            unsafe_allow_html=True,
        )
 
    # Metric cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Churn Probability</div>
            <div class="value" style="color:{risk_color}">{probability:.1%}</div>
            <div class="sub">threshold: 50%</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Risk Level</div>
            <div class="value" style="color:{risk_color}">{risk_level}</div>
            <div class="sub">Low / Medium / High</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Retention Score</div>
            <div class="value">{(1 - probability):.1%}</div>
            <div class="sub">probability of staying</div>
        </div>""", unsafe_allow_html=True)
 
    st.markdown("<br>", unsafe_allow_html=True)
 
    # Gauge + customer summary
    col_gauge, col_summary = st.columns([1.2, 1])
 
    with col_gauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 36, "color": "#1a2f5e"}},
            title={"text": "Churn Risk", "font": {"size": 16, "color": "#718096"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e0"},
                "bar": {"color": risk_color, "thickness": 0.25},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40],   "color": "#c6f6d5"},
                    {"range": [40, 70],  "color": "#fefcbf"},
                    {"range": [70, 100], "color": "#fed7d7"},
                ],
                "threshold": {
                    "line": {"color": "#2d3748", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        ))
        fig.update_layout(
            height=280,
            margin=dict(t=40, b=10, l=20, r=20),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with col_summary:
        st.markdown("**Customer Summary**")
        summary = {
            "Country": country,
            "Gender": gender,
            "Age": age,
            "Credit Score": credit_score,
            "Tenure": f"{tenure} yr",
            "Balance": f"€{balance:,.0f}",
            "Salary": f"€{estimated_salary:,.0f}",
            "Products": products_number,
            "Credit Card": "Yes" if credit_card else "No",
            "Active Member": "Yes" if active_member else "No",
        }
        for k, v in summary.items():
            col_k, col_v = st.columns([1, 1])
            col_k.markdown(f"<span style='color:#718096;font-size:.85rem'>{k}</span>", unsafe_allow_html=True)
            col_v.markdown(f"<span style='font-weight:600;font-size:.85rem'>{v}</span>", unsafe_allow_html=True)