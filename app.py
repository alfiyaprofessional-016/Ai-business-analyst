import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from model import train_model, predict_future
from datetime import datetime
import time

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Business Analyst",
    layout="wide",
    page_icon="📊"
)

# ==========================================
# TITLE
# ==========================================
st.title("📊 AI-Powered Real-Time Business Analytics System")

st.markdown("### 🚀 Upload Real-Time Sales Data for AI Analysis")

# ==========================================
# AUTO REFRESH OPTION
# ==========================================
refresh = st.sidebar.checkbox("🔄 Enable Real-Time Auto Refresh")

if refresh:
    time.sleep(5)
    st.rerun()

# ==========================================
# FILE UPLOAD
# ==========================================
file = st.file_uploader(
    "Upload your sales dataset (CSV)",
    type=["csv"]
)

# ==========================================
# MAIN LOGIC
# ==========================================
if file:

    # ==========================================
    # READ CSV
    # ==========================================
    try:
        data = pd.read_csv(file)
    except:
        data = pd.read_csv(file, encoding='latin1')

    # ==========================================
    # SHOW ORIGINAL COLUMNS
    # ==========================================
    st.subheader("📌 Dataset Columns")
    st.write(data.columns.tolist())

    # ==========================================
    # AUTO DETECT DATE COLUMN
    # ==========================================
    date_found = False

    for col in data.columns:
        if "date" in col.lower():
            data[col] = pd.to_datetime(data[col], errors='coerce')
            data.rename(columns={col: "Date"}, inplace=True)
            date_found = True
            break

    # ==========================================
    # AUTO DETECT REVENUE COLUMN
    # ==========================================
    revenue_found = False

    for col in data.columns:
        if col.lower() in [
            "revenue",
            "sales",
            "amount",
            "income",
            "price",
            "profit"
        ]:
            data.rename(columns={col: "Revenue"}, inplace=True)
            revenue_found = True
            break

    # ==========================================
    # CHECK REQUIRED COLUMNS
    # ==========================================
    if not date_found:
        st.error("❌ No Date column detected")
        st.stop()

    if not revenue_found:
        st.error("❌ No Revenue/Sales column detected")
        st.stop()

    # ==========================================
    # CLEAN DATA
    # ==========================================
    data["Revenue"] = pd.to_numeric(
        data["Revenue"],
        errors='coerce'
    )

    data = data.dropna(subset=["Date", "Revenue"])

    data = data.sort_values(by="Date")

    # ==========================================
    # ADD EXTRA FEATURES
    # ==========================================
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Month_Name"] = data["Date"].dt.strftime("%B")

    # ==========================================
    # DASHBOARD KPIs
    # ==========================================
    st.subheader("📈 Business KPI Dashboard")

    total_sales = data["Revenue"].sum()
    avg_sales = data["Revenue"].mean()
    max_sales = data["Revenue"].max()
    total_records = len(data)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💰 Total Revenue", f"{total_sales:,.2f}")
    col2.metric("📊 Average Revenue", f"{avg_sales:,.2f}")
    col3.metric("🚀 Highest Revenue", f"{max_sales:,.2f}")
    col4.metric("📝 Total Records", total_records)

    # ==========================================
    # DATA PREVIEW
    # ==========================================
    st.subheader("📄 Real-Time Dataset Preview")
    st.dataframe(data, use_container_width=True)

    # ==========================================
    # SALES TREND
    # ==========================================
    st.subheader("📈 Real-Time Sales Trend")

    trend = data.groupby("Date", as_index=False)["Revenue"].sum()

    fig = px.line(
        trend,
        x="Date",
        y="Revenue",
        markers=True,
        title="Sales Trend Analysis"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # MONTHLY REVENUE
    # ==========================================
    st.subheader("📅 Monthly Revenue Analysis")

    monthly_sales = data.groupby(
        "Month_Name",
        as_index=False
    )["Revenue"].sum()

    fig2 = px.bar(
        monthly_sales,
        x="Month_Name",
        y="Revenue",
        title="Monthly Revenue"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ==========================================
    # YEARLY REVENUE
    # ==========================================
    st.subheader("📆 Yearly Revenue Analysis")

    yearly_sales = data.groupby(
        "Year",
        as_index=False
    )["Revenue"].sum()

    fig3 = px.line(
        yearly_sales,
        x="Year",
        y="Revenue",
        markers=True,
        title="Yearly Revenue"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==========================================
    # COMPANY ANALYSIS
    # ==========================================
    company_col = None

    for col in data.columns:
        if col.lower() in [
            "company",
            "customer",
            "brand"
        ]:
            company_col = col
            break

    if company_col:

        st.subheader("🏢 Company Revenue Analysis")

        company_sales = data.groupby(
            company_col,
            as_index=False
        )["Revenue"].sum()

        fig4 = px.pie(
            company_sales,
            names=company_col,
            values="Revenue",
            title="Revenue by Company"
        )

        st.plotly_chart(fig4, use_container_width=True)

    # ==========================================
    # PRODUCT ANALYSIS
    # ==========================================
    product_col = None

    for col in data.columns:
        if "product" in col.lower():
            product_col = col
            break

    if product_col:

        st.subheader("🛍️ Product Performance")

        product_sales = data.groupby(
            product_col,
            as_index=False
        )["Revenue"].sum()

        fig5 = px.bar(
            product_sales,
            x=product_col,
            y="Revenue",
            title="Best Selling Products"
        )

        st.plotly_chart(fig5, use_container_width=True)

    # ==========================================
    # HISTOGRAM
    # ==========================================
    st.subheader("📊 Revenue Distribution")

    fig6 = px.histogram(
        data,
        x="Revenue",
        nbins=20,
        title="Revenue Histogram"
    )

    st.plotly_chart(fig6, use_container_width=True)

    # ==========================================
    # AI MODEL TRAINING
    # ==========================================
    st.subheader("🤖 AI Sales Prediction Model")

    model = train_model(data)

    # ==========================================
    # FUTURE PREDICTION
    # ==========================================
    future_months = [7, 8, 9, 10, 11, 12]

    predictions = predict_future(
        model,
        future_months
    )

    pred_df = pd.DataFrame({
        "Future Month": future_months,
        "Predicted Revenue": predictions
    })

    st.dataframe(pred_df, use_container_width=True)

    fig7 = px.line(
        pred_df,
        x="Future Month",
        y="Predicted Revenue",
        markers=True,
        title="AI Future Revenue Prediction"
    )

    st.plotly_chart(fig7, use_container_width=True)

    # ==========================================
    # AI INSIGHTS
    # ==========================================
    st.subheader("🧠 AI Business Insights")

    st.success(f"💰 Total Revenue Generated: {total_sales:,.2f}")

    if company_col:
        best_company = company_sales.loc[
            company_sales["Revenue"].idxmax()
        ][company_col]

        st.info(f"🏆 Best Performing Company: {best_company}")

    if product_col:
        best_product = product_sales.loc[
            product_sales["Revenue"].idxmax()
        ][product_col]

        st.info(f"🔥 Best Selling Product: {best_product}")

    # ==========================================
    # GROWTH DETECTION
    # ==========================================
    if len(predictions) > 1:

        if predictions[-1] > predictions[0]:

            growth = (
                (predictions[-1] - predictions[0])
                / predictions[0]
            ) * 100

            st.success(
                f"📈 Expected Business Growth: {growth:.2f}%"
            )

        else:

            st.warning(
                "📉 Revenue may decrease in future months"
            )

    # ==========================================
    # DOWNLOAD REPORT
    # ==========================================
    st.subheader("⬇️ Download Processed Data")

    csv = data.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="📥 Download Processed CSV",
        data=csv,
        file_name="processed_business_data.csv",
        mime="text/csv"
    )

# ==========================================
# NO FILE
# ==========================================
else:

    st.info("📂 Please upload a CSV dataset to start analysis")