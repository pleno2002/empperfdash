
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import base64

st.set_page_config(page_title="Employee Performance AI Dashboard", layout="wide")

st.title("📊 Employee Performance AI Dashboard")

# Upload CSV
uploaded_file = st.file_uploader("Upload an employee performance CSV file", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Basic validation
    required_columns = {"Department", "Gender", "Job Title", "Age", "Performance Score", "Promotion Eligible"}
    if not required_columns.issubset(df.columns):
        st.error(f"❌ Missing columns: {required_columns - set(df.columns)}")
        st.stop()

    # Preprocess Age Group
    bins = [0, 25, 35, 45, 55, 100]
    labels = ['<25', '25-35', '35-45', '45-55', '55+']
    df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=False)

    # Sidebar filters
    st.sidebar.header("🔍 Filter Options")
    selected_dept = st.sidebar.multiselect("Department", options=df["Department"].unique(), default=df["Department"].unique())
    selected_gender = st.sidebar.multiselect("Gender", options=df["Gender"].unique(), default=df["Gender"].unique())
    selected_job = st.sidebar.multiselect("Job Title", options=df["Job Title"].unique(), default=df["Job Title"].unique())
    selected_age = st.sidebar.multiselect("Age Group", options=df["Age Group"].unique(), default=df["Age Group"].unique())

    # AI model selector
    model_choice = st.sidebar.radio("🤖 Select AI Model", ["Decision Tree", "Generative AI Model"])

    # Filter the dataset
    filtered_df = df[
        (df["Department"].isin(selected_dept)) &
        (df["Gender"].isin(selected_gender)) &
        (df["Job Title"].isin(selected_job)) &
        (df["Age Group"].isin(selected_age))
    ]

    # Simulate AI model adjustments
    if model_choice == "Decision Tree":
        filtered_df["Adjusted Score"] = filtered_df["Performance Score"] + np.random.normal(0, 1, size=len(filtered_df))
    elif model_choice == "Generative AI Model":
        filtered_df["Adjusted Score"] = filtered_df["Performance Score"] * np.random.uniform(0.95, 1.10, size=len(filtered_df))

    filtered_df["Adjusted Score"] = filtered_df["Adjusted Score"].clip(0, 100)

    # Layout for charts
    st.subheader("📈 Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        st.write("### 🎯 Distribution of Adjusted Performance Scores")
        fig1, ax1 = plt.subplots()
        sns.histplot(filtered_df["Adjusted Score"], kde=True, ax=ax1, color='skyblue')
        st.pyplot(fig1)

        st.write("### 📊 Average Adjusted Score by Department")
        avg_dept = filtered_df.groupby("Department")["Adjusted Score"].mean().sort_values()
        st.bar_chart(avg_dept)

    with col2:
        st.write("### 🧮 Promotion Eligibility Count by Gender")
        promo_count = filtered_df.groupby(["Gender", "Promotion Eligible"]).size().unstack()
        st.bar_chart(promo_count)

        st.write("### 👥 Adjusted Score by Age Group and Gender")
        fig2, ax2 = plt.subplots()
        sns.boxplot(data=filtered_df, x="Age Group", y="Adjusted Score", hue="Gender", ax=ax2)
        st.pyplot(fig2)

    # Custom report download
    st.subheader("📝 Generate Custom Employee Performance Report")
    if st.button("Generate Report"):
        report_buffer = StringIO()
        report_buffer.write("Employee Performance Report\n")
        report_buffer.write(f"Model Used: {model_choice}\n")
        report_buffer.write(f"Departments: {', '.join(selected_dept)}\n")
        report_buffer.write(f"Genders: {', '.join(selected_gender)}\n")
        report_buffer.write(f"Job Titles: {', '.join(selected_job)}\n")
        report_buffer.write(f"Age Groups: {', '.join(map(str, selected_age))}\n\n")
        report_buffer.write(filtered_df[["Department", "Gender", "Job Title", "Age Group", "Adjusted Score"]].to_string(index=False))

        report_str = report_buffer.getvalue()
        b64 = base64.b64encode(report_str.encode()).decode()
        href = f'<a href="data:file/txt;base64,{b64}" download="employee_performance_report.txt">📥 Download Report (.txt)</a>'
        st.markdown(href, unsafe_allow_html=True)

    # Download filtered data
    st.subheader("📂 Download Options")

    csv_buffer = filtered_df.to_csv(index=False)
    b64_csv = base64.b64encode(csv_buffer.encode()).decode()
    href_csv = f'<a href="data:file/csv;base64,{b64_csv}" download="filtered_employee_data.csv">⬇️ Download Filtered Data (.csv)</a>'
    st.markdown(href_csv, unsafe_allow_html=True)

    # Download Python code
    with open(__file__, "r") as f:
        python_code = f.read()
    b64_code = base64.b64encode(python_code.encode()).decode()
    href_code = f'<a href="data:file/py;base64,{b64_code}" download="dashboard_code.py">🐍 Download Python Code (.py)</a>'
    st.markdown(href_code, unsafe_allow_html=True)
else:
    st.info("👈 Upload a CSV to get started.")
