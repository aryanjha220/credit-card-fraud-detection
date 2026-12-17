"""
app.py - Streamlit dashboard for the Credit Card Fraud Detection System.

Run:  streamlit run app.py   (after running `python train.py` once)

Streamlit re-runs this whole file from top to bottom every time you click or
move something. That's why we cache the slow things (loading models / data).
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from config import (BEST_MODEL_PATH, DATA_PATH, FEATURES, MODEL_NAMES,
                    RESULTS_PATH, SCALER_PATH, TARGET, model_path)

# ------------------------------------------------------------------
# Page setup + a little CSS for the risk badges
# ------------------------------------------------------------------
st.set_page_config(page_title="Fraud Detection System", page_icon="💳", layout="wide")
sns.set_theme(style="whitegrid")

st.markdown("""
<style>
.result-card {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;}
.result-fraud {background:#FEE2E2; border-left: 8px solid #DC2626;}
.result-legit {background:#DCFCE7; border-left: 8px solid #16A34A;}
.result-card h2 {margin: 0 0 .2rem 0;}
.badge {display:inline-block; padding: .25rem .8rem; border-radius: 999px;
        color: white; font-weight: 600; font-size: .9rem;}
.badge-low {background:#16A34A;} .badge-medium {background:#D97706;} .badge-high {background:#DC2626;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Loading helpers (cached so they only run once, not on every click)
# ------------------------------------------------------------------
@st.cache_data
def load_results() -> dict:
    with open(RESULTS_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


@st.cache_resource
def load_model(name: str):
    return joblib.load(model_path(name))


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Class"] = df[TARGET].map({0: "Legitimate", 1: "Fraud"})  # readable labels for charts
    return df


def show_fig(fig):
    """Display a matplotlib figure in Streamlit, then free its memory."""
    st.pyplot(fig)
    plt.close(fig)


# Stop early with a friendly message if the user forgot to train first
if not (RESULTS_PATH.exists() and SCALER_PATH.exists() and BEST_MODEL_PATH.exists()):
    st.error("No trained model found yet. Please run `python train.py` first, then refresh this page.")
    st.stop()

results = load_results()
scaler = load_scaler()
best_name = results["best_model"]

# ------------------------------------------------------------------
# Sidebar: choose the model + decision threshold
# ------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    chosen_model_name = st.selectbox(
        "Model used for predictions", MODEL_NAMES, index=MODEL_NAMES.index(best_name))
    st.caption(f"⭐ Best model from training: **{best_name}**")
    threshold = st.slider(
        "Fraud threshold", 0.05, 0.95, 0.50, 0.05,
        help="A transaction is flagged as FRAUD when its fraud probability is at or above "
             "this value. Lower = catch more fraud but more false alarms (higher recall, lower precision).")
    st.markdown("---")
    st.caption("Built with Scikit-Learn, XGBoost, SMOTE and Streamlit.")

st.title("💳 Credit Card Fraud Detection System")
st.caption("Machine-learning dashboard: predict fraud, compare models and explore the data.")

tab_predict, tab_compare, tab_eda = st.tabs(
    ["🔍 Predict Transaction", "📊 Model Comparison", "📈 EDA & Data Insights"])

# ==================================================================
# TAB 1 - PREDICT TRANSACTION
# ==================================================================
# Two ready-made examples so beginners can try the app instantly
TYPICAL = dict(amount=45.0, hour=14, distance_from_home_km=5.0, distance_from_last_txn_km=3.0,
               ratio_to_median_purchase=1.0, txn_count_last_24h=2,
               is_online=False, used_chip=True, used_pin=True, is_foreign=False)
SUSPICIOUS = dict(amount=1800.0, hour=3, distance_from_home_km=900.0, distance_from_last_txn_km=700.0,
                  ratio_to_median_purchase=9.0, txn_count_last_24h=9,
                  is_online=True, used_chip=False, used_pin=False, is_foreign=True)


def load_example(example: dict):
    """Button callback: copy example values into the input widgets."""
    for key, value in example.items():
        st.session_state[key] = value


# Give every input a starting value the first time the app opens
for key, value in TYPICAL.items():
    st.session_state.setdefault(key, value)


def risk_level(prob: float):
    """Turn a probability into a human-friendly risk badge."""
    if prob < 0.30:
        return "Low Risk", "badge-low"
    if prob < 0.70:
        return "Medium Risk", "badge-medium"
    return "High Risk", "badge-high"


with tab_predict:
    st.subheader("Enter transaction details")
    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("✅ Load typical purchase", on_click=load_example, args=(TYPICAL,))
    b2.button("🚨 Load suspicious purchase", on_click=load_example, args=(SUSPICIOUS,))

    left, right = st.columns([3, 2], gap="large")

    with left:
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Amount (USD)", min_value=1.0, max_value=20000.0, step=10.0, key="amount")
            st.slider("Hour of day (0-23)", 0, 23, key="hour")
            st.slider("Distance from home (km)", 0.0, 3000.0, step=1.0, key="distance_from_home_km")
            st.slider("Distance from last transaction (km)", 0.0, 3000.0, step=1.0,
                      key="distance_from_last_txn_km")
        with c2:
            st.slider("Amount vs. customer's usual purchase (x)", 0.05, 30.0, step=0.05,
                      key="ratio_to_median_purchase",
                      help="1.0 = a normal purchase for this customer, 5.0 = five times bigger")
            st.slider("Transactions in last 24h", 0, 30, key="txn_count_last_24h")
            st.toggle("Online purchase (card not present)", key="is_online")
            st.toggle("Chip used", key="used_chip")
            st.toggle("PIN entered", key="used_pin")
            st.toggle("Foreign merchant", key="is_foreign")

    # Build a one-row table in the SAME column order used during training
    row = pd.DataFrame([{f: float(st.session_state[f]) for f in FEATURES}])[FEATURES]
    # The model was trained on scaled data, so scale the input the same way
    row_scaled = scaler.transform(row)
    model = load_model(chosen_model_name)
    fraud_prob = float(model.predict_proba(row_scaled)[0, 1])
    is_fraud = fraud_prob >= threshold
    risk_text, risk_class = risk_level(fraud_prob)

    with right:
        st.subheader("Prediction")
        if is_fraud:
            st.markdown(f"""<div class="result-card result-fraud">
                <h2>🚨 FRAUD</h2><span class="badge {risk_class}">{risk_text}</span></div>""",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="result-card result-legit">
                <h2>✅ LEGITIMATE</h2><span class="badge {risk_class}">{risk_text}</span></div>""",
                        unsafe_allow_html=True)

        st.metric("Fraud probability", f"{fraud_prob:.1%}")
        st.progress(min(max(fraud_prob, 0.0), 1.0))
        st.caption(f"Model: {chosen_model_name} · threshold: {threshold:.0%}")

        # Simple, human-readable rules - NOT the model - to help explain the result
        flags = []
        s = st.session_state
        if s["ratio_to_median_purchase"] >= 3: flags.append("Amount is much larger than usual")
        if s["distance_from_home_km"] >= 100: flags.append("Far away from the cardholder's home")
        if s["distance_from_last_txn_km"] >= 100: flags.append("Far from the previous transaction")
        if s["hour"] < 6: flags.append("Made late at night (0-5 AM)")
        if s["txn_count_last_24h"] >= 6: flags.append("Many transactions in 24 hours")
        if s["is_online"]: flags.append("Online purchase (no chip/PIN possible)")
        if s["is_foreign"]: flags.append("Foreign merchant")
        with st.expander("Quick red-flag checklist", expanded=True):
            if flags:
                for flag in flags:
                    st.write(f"⚠️ {flag}")
            else:
                st.write("👍 No obvious red flags.")
            st.caption("These are simple rules for explanation only; the prediction comes from the ML model.")

# ==================================================================
# TAB 2 - MODEL COMPARISON
# ==================================================================
with tab_compare:
    st.subheader("How do the 3 models perform on unseen test data?")
    st.caption(f"Test set: {results['test_set_size']:,} transactions, "
               f"of which only {results['test_set_fraud']} are fraud (just like the real world).")

    # Build the metrics table
    table = pd.DataFrame({
        name: {
            "Precision": results["models"][name]["precision"],
            "Recall": results["models"][name]["recall"],
            "F1-Score": results["models"][name]["f1"],
            "ROC-AUC": results["models"][name]["roc_auc"],
        } for name in MODEL_NAMES
    }).T
    table.index.name = "Model"
    table.index = [f"⭐ {n}" if n == best_name else n for n in table.index]  # star the winner

    metric_cfg = {col: st.column_config.ProgressColumn(col, min_value=0.0, max_value=1.0, format="%.3f")
                  for col in table.columns}
    st.dataframe(table, column_config=metric_cfg, use_container_width=True)  # click headers to sort
    st.success(f"⭐ **{best_name}** was selected as the best model (highest F1-score).")

    # Grouped bar chart of all metrics
    melted = table.reset_index(names="Model").melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_title("Metric comparison")
    ax.legend(loc="lower right")
    show_fig(fig)

    col_cm, col_roc = st.columns(2, gap="large")

    with col_cm:
        st.markdown("#### Confusion Matrix")
        cm_model = st.selectbox("Choose a model", MODEL_NAMES, index=MODEL_NAMES.index(best_name),
                                key="cm_model")
        cm = np.array(results["models"][cm_model]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        show_fig(fig)
        tn, fp, fn, tp = cm.ravel()
        st.caption(f"✅ {tp} frauds caught · ❌ {fn} frauds missed · "
                   f"⚠️ {fp} false alarms · {tn:,} legit passed correctly")

    with col_roc:
        st.markdown("#### ROC Curves")
        fig, ax = plt.subplots(figsize=(4.5, 4.4))
        for name in MODEL_NAMES:
            m = results["models"][name]
            ax.plot(m["fpr"], m["tpr"], label=f"{name} ({m['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8)
        show_fig(fig)

    with st.expander("📘 How to read these metrics"):
        st.markdown("""
- **Precision** - of all transactions we flagged as fraud, how many really were? *(low = many false alarms)*
- **Recall** - of all real frauds, how many did we catch? *(low = fraud slips through)*
- **F1-Score** - a single number that balances precision and recall.
- **ROC-AUC** - how well the model ranks fraud above legitimate overall (1.0 = perfect, 0.5 = coin flip).
""")

# ==================================================================
# TAB 3 - EDA & DATA INSIGHTS
# ==================================================================
with tab_eda:
    if not DATA_PATH.exists():
        st.warning("transactions.csv not found. Run `python data/generate_data.py`.")
    else:
        df = load_data()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Transactions", f"{len(df):,}")
        k2.metric("Fraud cases", f"{int(df[TARGET].sum()):,}")
        k3.metric("Fraud rate", f"{df[TARGET].mean():.2%}")
        k4.metric("Avg fraud amount", f"${df.loc[df[TARGET] == 1, 'amount'].mean():,.0f}")

        # ---- Class imbalance: before vs after SMOTE ----
        st.subheader("Class imbalance: before vs. after SMOTE")
        counts = results["class_counts"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
        for ax, key, title in zip(axes, ["before_smote", "after_smote"],
                                  ["Before SMOTE (real training data)", "After SMOTE (balanced)"]):
            vals = [counts[key]["legitimate"], counts[key]["fraud"]]
            ax.bar(["Legitimate", "Fraud"], vals, color=["#4F46E5", "#DC2626"])
            ax.set_title(title)
            ax.set_ylabel("Number of transactions")
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:,}", ha="center", va="bottom")
        plt.tight_layout()
        show_fig(fig)
        st.caption("SMOTE is applied to the training set only. It creates synthetic fraud examples so the "
                   "model doesn't just learn to say 'legitimate' every time.")

        # ---- Amount distribution ----
        st.subheader("Transaction amount distribution")
        a1, a2 = st.columns(2)
        with a1:
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            sns.histplot(data=df, x="amount", hue="Class", log_scale=True, stat="density",
                         common_norm=False, bins=40, element="step",
                         palette={"Legitimate": "#4F46E5", "Fraud": "#DC2626"}, ax=ax)
            ax.set_title("Amount (log scale)")
            show_fig(fig)
        with a2:
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            sns.boxplot(data=df, x="Class", y="amount", hue="Class", order=["Legitimate", "Fraud"],
                        palette={"Legitimate": "#4F46E5", "Fraud": "#DC2626"},
                        legend=False, showfliers=False, ax=ax)
            ax.set_title("Amount by class (outliers hidden)")
            show_fig(fig)

        # ---- More insights ----
        st.subheader("More insights")
        m1, m2 = st.columns(2)
        with m1:
            by_hour = df.groupby("hour")[TARGET].mean() * 100
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.bar(by_hour.index, by_hour.values, color="#D97706")
            ax.set_xlabel("Hour of day")
            ax.set_ylabel("Fraud rate (%)")
            ax.set_title("Fraud rate by hour")
            show_fig(fig)
        with m2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            corr = df[FEATURES + [TARGET]].corr()
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar=True)
            ax.set_title("Feature correlation")
            show_fig(fig)

        with st.expander("🔎 Peek at the raw data"):
            st.dataframe(df.drop(columns="Class").head(100), use_container_width=True)
