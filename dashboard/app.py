import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import requests

st.set_page_config(
    page_title="Equipment Health Monitor",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load models ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    iso = joblib.load("ml/models/isolation_forest.pkl")
    rf  = joblib.load("ml/models/random_forest.pkl")
    gb  = joblib.load("ml/models/gradient_boosting.pkl")
    sc  = joblib.load("ml/models/scaler.pkl")
    le  = joblib.load("ml/models/label_encoder.pkl")
    return iso, rf, gb, sc, le

@st.cache_data
def load_data():
    try:
        r = requests.get("http://localhost:8080/api/sensor-data?limit=10000", timeout=3)
        df = pd.DataFrame(r.json())
    except:
        df = pd.read_csv("ml/data/sensor_data.csv")

    numeric_cols = ["air_temp", "process_temp", "rotational_speed", "torque", "tool_wear"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df["machine_failure"] = pd.to_numeric(df["machine_failure"], errors="coerce")
    return df

iso_forest, rf_model, gb_model, scaler, le = load_models()
df = load_data()

features = ["air_temp", "process_temp", "rotational_speed", "torque", "tool_wear"]
X_scaled = scaler.transform(df[features])
df["anomaly_score"]       = iso_forest.decision_function(X_scaled)
df["anomaly_flag"]        = (iso_forest.predict(X_scaled) == -1).astype(int)
df["failure_probability"] = rf_model.predict_proba(X_scaled)[:, 1]
df["predicted_type"]      = le.inverse_transform(gb_model.predict(X_scaled))

# ── Sidebar filters ──────────────────────────────────────────
st.sidebar.title("Filters")
machine_type = st.sidebar.multiselect(
    "Machine Type", options=df["type"].unique().tolist(),
    default=df["type"].unique().tolist()
)
risk_threshold = st.sidebar.slider("High Risk Threshold", 0.0, 1.0, 0.7, 0.05)
show_anomalies_only = st.sidebar.checkbox("Show anomalies only", False)

filtered = df[df["type"].isin(machine_type)]
if show_anomalies_only:
    filtered = filtered[filtered["anomaly_flag"] == 1]

# ── Header ───────────────────────────────────────────────────
st.title("🏭 Industrial Equipment Health Monitor")
st.caption("AI4I 2020 UCI Dataset · 10,000 real sensor records · Anomaly detection + failure prediction")

# ── KPI row ──────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Records",      f"{len(filtered):,}")
k2.metric("Actual Failures",    f"{int(filtered['machine_failure'].sum()):,}",
          delta=f"{filtered['machine_failure'].mean()*100:.1f}%", delta_color="inverse")
k3.metric("Anomalies Detected", f"{int(filtered['anomaly_flag'].sum()):,}")
k4.metric("High Risk (AI)",
          f"{int((filtered['failure_probability'] >= risk_threshold).sum()):,}")
k5.metric("Avg Torque",         f"{filtered['torque'].mean():.1f} Nm")

st.divider()

# ── Charts row 1 ─────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("Temperature vs Rotational Speed")
    fig = px.scatter(
        filtered.sample(min(2000, len(filtered))),
        x="rotational_speed", y="air_temp",
        color="failure_type",
        size="torque",
        hover_data=["tool_wear", "process_temp"],
        color_discrete_sequence=px.colors.qualitative.Bold,
        height=350
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Failure Type Breakdown")
    type_counts = filtered["failure_type"].value_counts().reset_index()
    type_counts.columns = ["Failure Type", "Count"]
    fig2 = px.bar(
        type_counts, x="Count", y="Failure Type",
        orientation="h",
        color="Count",
        color_continuous_scale="Reds",
        height=350
    )
    fig2.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── Charts row 2 ─────────────────────────────────────────────
c3, c4 = st.columns(2)

with c3:
    st.subheader("Failure Probability Distribution")
    fig3 = px.histogram(
        filtered, x="failure_probability", nbins=50,
        color_discrete_sequence=["#7F77DD"],
        height=300
    )
    fig3.add_vline(x=risk_threshold, line_dash="dash", line_color="red",
                   annotation_text=f"Risk threshold: {risk_threshold}")
    fig3.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.subheader("Tool Wear vs Torque (Anomalies Highlighted)")
    fig4 = px.scatter(
        filtered.sample(min(2000, len(filtered))),
        x="tool_wear", y="torque",
        color="anomaly_flag",
        color_discrete_map={0: "#3B8BD4", 1: "#E8593C"},
        labels={"anomaly_flag": "Anomaly"},
        height=300
    )
    fig4.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig4, use_container_width=True)

# ── High risk table ───────────────────────────────────────────
st.subheader("⚠️ High Risk Records")
high_risk = filtered[filtered["failure_probability"] >= risk_threshold][[
    "timestamp", "type", "air_temp", "process_temp",
    "rotational_speed", "torque", "tool_wear",
    "failure_probability", "predicted_type"
]].sort_values("failure_probability", ascending=False).head(25)

# st.dataframe(
#     high_risk.style.background_gradient(subset=["failure_probability"], cmap="Reds"),
#     use_container_width=True
# )
st.dataframe(
    high_risk,
    use_container_width=True
)

# ── AI Chatbot ────────────────────────────────────────────────
st.divider()
st.subheader("💬 Ask the AI About Your Equipment Data")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("e.g. Which failure type is most common? What causes heat dissipation failures?"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    summary = f"""
    You are an equipment health monitoring AI assistant.
    Current dataset summary (AI4I 2020 UCI Predictive Maintenance):
    - Total records: {len(filtered):,}
    - Actual machine failures: {int(filtered['machine_failure'].sum())} ({filtered['machine_failure'].mean()*100:.1f}%)
    - AI-detected anomalies: {int(filtered['anomaly_flag'].sum())}
    - High risk records: {int((filtered['failure_probability'] >= risk_threshold).sum())}
    - Failure type breakdown: {filtered['failure_type'].value_counts().to_dict()}
    - Avg air temperature: {filtered['air_temp'].mean():.1f} K
    - Avg torque: {filtered['torque'].mean():.1f} Nm
    - Avg tool wear: {filtered['tool_wear'].mean():.1f} min
    - Machine types filtered: {machine_type}
    User question: {prompt}
    Answer concisely and helpfully. Use the data above to back up your answer.
    """

    try:
        import anthropic
        client = anthropic.Anthropic()
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=600,
            messages=[{"role": "user", "content": summary}]
        )
        answer = response.content[0].text
    except Exception as e:
        ft = filtered["failure_type"].value_counts()
        answer = (f"Most common failure: {ft.index[0]} ({ft.iloc[0]} cases). "
                  f"Total failures: {int(filtered['machine_failure'].sum())} of {len(filtered):,} records "
                  f"({filtered['machine_failure'].mean()*100:.1f}%).")

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()