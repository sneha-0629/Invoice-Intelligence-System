import streamlit as st
import pandas as pd
import joblib
from PIL import Image

# PAGE SETTINGS
st.set_page_config(
    page_title="AI Invoice Intelligence",
    page_icon="📊",
    layout="wide"
)

# LOAD MODELS
freight_model = joblib.load("models/freight_model.pkl")
freight_scaler = joblib.load("models/freight_scaler.pkl")

flag_model = joblib.load("models/invoice_flag_model.pkl")
flag_scaler = joblib.load("models/invoice_scaler.pkl")

# LOAD IMAGES
banner = Image.open("Images/dashboard.jpg")
freight_img = Image.open("Images/logistics.jpg")
invoice_img = Image.open("Images/invoice.jpg")  

# HEADER
st.image(banner, use_container_width=True)

st.markdown("""
# 🚚 AI Invoice Intelligence System
### Predict Freight Costs and Detect Risky Invoices using Machine Learning
""")

st.markdown("---")

# SIDEBAR
st.sidebar.title("📥 Enter Invoice Details")

invoice_quantity = st.sidebar.number_input("Invoice Quantity", 1, 10000, 10)
invoice_dollars = st.sidebar.number_input("Invoice Dollars", 0.0, 1000000.0, 1000.0)
freight = st.sidebar.number_input("Freight Cost", 0.0, 100000.0, 100.0)
total_item_quantity = st.sidebar.number_input("Total Item Quantity", 1, 10000, 10)
total_item_dollars = st.sidebar.number_input("Total Item Dollars", 0.0, 1000000.0, 1000.0)

# PREPARE DATA
reg_data = pd.DataFrame({
    "invoice_quantity":[invoice_quantity],
    "invoice_dollars":[invoice_dollars],
    "total_item_quantity":[total_item_quantity],
    "total_item_dollars":[total_item_dollars]
})

cls_data = pd.DataFrame({
    "invoice_quantity":[invoice_quantity],
    "invoice_dollars":[invoice_dollars],
    "Freight":[freight],
    "total_item_quantity":[total_item_quantity],
    "total_item_dollars":[total_item_dollars]
})

reg_scaled = freight_scaler.transform(reg_data)
cls_scaled = flag_scaler.transform(cls_data)

predicted_freight = freight_model.predict(reg_scaled)[0]
invoice_flag = flag_model.predict(cls_scaled)[0]

st.markdown("## 📊 Prediction Results")

col1, col2 = st.columns(2)

# FREIGHT CARD
with col1:
    st.image(freight_img)
    st.markdown("""
    ### 🚚 Freight Cost Prediction
    """)
    st.metric(
        label="Predicted Freight Cost",
        value=f"${predicted_freight:,.2f}"
    )

# INVOICE RISK CARD
with col2:
    st.image(invoice_img)
    st.markdown("""
    ### ⚠️ Invoice Risk Detection
    """)

    if invoice_flag == 1:
        st.error("🚨 High Risk Invoice Detected")
    else:
        st.success("✅ Invoice Appears Safe")

st.markdown("---")

# DATA TABLE
st.markdown("## 📋 Invoice Summary")

display_df = pd.DataFrame({
    "Invoice Quantity":[invoice_quantity],
    "Invoice Dollars":[invoice_dollars],
    "Freight":[freight],
    "Total Item Quantity":[total_item_quantity],
    "Total Item Dollars":[total_item_dollars],
    "Predicted Freight":[predicted_freight],
    "Invoice Risk":["High Risk" if invoice_flag else "Safe"]
})

st.dataframe(display_df, use_container_width=True)

st.markdown("---")

# FOOTER
st.markdown("""
<center>

### Built with ❤️ using Python, SQLite, Scikit-Learn & Streamlit

</center>
""", unsafe_allow_html=True)