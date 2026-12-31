import matplotlib.pyplot as plt
import streamlit as st

from src.predict import CHANNELS, PRICING_STRATEGIES, PRODUCT_CATEGORIES, explain, load_pipeline, score

FEATURE_LABELS = {
    'Total_Spend': 'Total spend',
    'Avg_Transaction_Value': 'Average transaction',
    'Transaction_Variability': 'Spending variability',
    'Transaction_Frequency': 'Number of transactions',
    'Recency': 'Days since last transaction',
    'ProductCategory_WOE': 'Product category',
    'ChannelId_WOE': 'Channel',
    'PricingStrategy_WOE': 'Pricing strategy',
}

st.set_page_config(page_title="Credit Risk Score", layout="wide")
pipeline = st.cache_resource(load_pipeline)()

st.title("Credit Risk Score")
st.markdown(
    "Scores a customer with no credit history from how they buy. A high score means they behave "
    "like the **least active customers** in the data. It is not a record of real missed payments."
)

side = st.sidebar
side.header("Customer")
customer = {
    'Total_Spend': side.number_input("Total spend", min_value=0.0, value=5000.0),
    'Avg_Transaction_Value': side.number_input("Average transaction value", min_value=0.0, value=500.0),
    'Transaction_Frequency': side.number_input("Number of transactions", min_value=1, value=10),
    'Transaction_Variability': side.number_input("Spending variability (std. dev.)", min_value=0.0, value=50.0),
    'Recency': side.number_input("Days since last transaction", min_value=0, value=2),
    'ProductCategory': side.selectbox(
        "Most used product", PRODUCT_CATEGORIES, format_func=lambda name: name.replace('_', ' ').capitalize()),
    'ChannelId': side.selectbox("Channel", CHANNELS, index=2, format_func=lambda name: name.replace('Id_', ' ')),
    'PricingStrategy': side.selectbox("Pricing strategy", PRICING_STRATEGIES, index=2),
}

risk = score(pipeline, customer)
average, impact = explain(pipeline, customer)

left, right = st.columns([1, 2])
with left:
    st.metric("Risk score", f"{risk:.0%}")
    st.progress(risk)
    if risk > 0.5:
        st.error("High risk")
    else:
        st.success("Low risk")

with right:
    st.subheader("Why this score?")
    bars = impact.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([FEATURE_LABELS[name] for name in bars.index], bars * 100,
            color=['#c2410c' if value > 0 else '#15803d' for value in bars])
    ax.axvline(0, color='#444', linewidth=0.8)
    ax.set_xlabel("Change in score (percentage points)")
    ax.spines[['top', 'right', 'left']].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Average score: {average:.0%}. Orange bars raise this customer's score and green bars lower it (SHAP values).")
