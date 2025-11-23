import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Customer Segmentation Prediction")
st.write("Input customer data to predict their segment.")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Income", min_value=1000, max_value=100000, value=50000)
total_spending = st.number_input("Total Spending", min_value=100, max_value=10000, value=1000)  
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of Store Purchases", min_value=0, max_value=100, value=10)
num_web_visits_month = st.number_input("Number of Web Visits per Month", min_value=0, max_value=100, value=10)
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)

input_data = pd.DataFrame({
    'Age': [age],
    'Income': [income],
    "Total_Spending": [total_spending],
    "NumWebPurchases": [num_web_purchases],
    "NumStorePurchases": [num_store_purchases],
    "NumWebVisitsMonth": [num_web_visits_month],
    'Recency': [recency]
})

# Make sure input columns match the feature names the scaler was fitted with
if hasattr(scaler, 'feature_names_in_'):
    expected = list(scaler.feature_names_in_)
    # common human-readable variants that may appear — map them to trained column names
    common_map = {
        'Number of Store Purchases': 'NumStorePurchases',
        'Number of Web Purchases': 'NumWebPurchases',
        'Number of Web Visits per Month': 'NumWebVisitsMonth',
        'Total Spending': 'Total_Spending'
    }
    # rename any common variants
    input_data = input_data.rename(columns={k: v for k, v in common_map.items() if k in input_data.columns})
    missing = [c for c in expected if c not in input_data.columns]
    extra = [c for c in input_data.columns if c not in expected]
    if missing:
        raise ValueError(f"Input is missing expected features required by scaler: {missing}.\n" \
                         f"Available columns: {list(input_data.columns)}")
    # Reorder columns to match expected order
    input_data = input_data[expected]
else:
    # If scaler doesn't expose feature names, just ensure column order is consistent with training
    pass

input_scaled = scaler.transform(input_data)

if st.button("Predict Segment"):
    cluster = kmeans.predict(input_scaled)
    st.write(f"The predicted customer segment is: Cluster {cluster[0]}")
    st.write("""
             
             Cluster Summary:
             
**Cluster 0 — Window‑Shoppers (Low Conversion):** Low income & spending; low web and store purchases; high web visits; high recency; medium age.

- Recommended action: Target with conversion‑focused incentives (time‑limited discounts, cart reminders, personalized product recommendations).

**Cluster 1 — Loyal Omnichannel Buyers:** Medium income & spending; high web and store purchases; high web visits; medium recency and age.

- Recommended action: Offer loyalty programs, cross‑sell bundles, and VIP perks to increase lifetime value.

**Cluster 2 — Premium In‑Store Patrons:** High income & spending; high store purchases; medium web purchases; low web visits; higher age.

- Recommended action: Provide white‑glove service, premium in‑store promotions, and targeted direct outreach.

**Cluster 3 — Recent Browsers (New/Active):** Low income & spending; low purchases; high web visits; low recency; medium age.

- Recommended action: Use welcome offers, onboarding flows, and first‑purchase discounts to convert.

**Cluster 4 — Affluent Store‑Focused Shoppers:** High income & spending; high store purchases; medium web purchases; low web visits; medium age.

- Recommended action: Deploy omni‑channel premium messaging, invitations to exclusive events, and targeted product recommendations.

**Cluster 5 — Mature Value Shoppers:** Low–medium income & spending; low web purchases; medium store purchases; medium web visits; higher age.

- Recommended action: Promote in‑store value offers, easy‑assist services, and offline‑friendly communications (phone, mail). """)
    
