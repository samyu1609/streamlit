# app.py
import streamlit as st
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF   # for PDF export

st.set_page_config(page_title="AI Personal Finance Assistant", layout="wide")

# ---- Simple login (demo only: use proper auth for production) ----
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def do_login(user, pwd):
    # demo credentials (replace with real auth / OAuth in production)
    if user == "demo" and pwd == "demo":
        st.session_state.logged_in = True
        st.success("Logged in")
    else:
        st.error("Invalid credentials")

if not st.session_state.logged_in:
    st.title("Sign in")
    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")
    if st.button("Login"):
        do_login(user, pwd)
    st.stop()

# ---- Main app (after login) ----
st.title("💰 AI Personal Finance Assistant")

tabs = st.tabs(["Upload & Analyze", "Forecast", "Chatbot", "Report"])

with tabs[0]:
    st.header("Upload CSVs")
    expense_file = st.file_uploader("expense_data.csv", type=["csv"])
    forecast_file = st.file_uploader("expense_forecast_data.csv", type=["csv"])
    if expense_file is not None:
        df_expense = pd.read_csv(expense_file)
        st.dataframe(df_expense.head())
        # do categorization & plotting here...

with tabs[1]:
    st.header("Forecast")
    if forecast_file is not None:
        df_forecast = pd.read_csv(forecast_file)
        df_forecast['Date'] = pd.to_datetime(df_forecast['Date'])
        daily = df_forecast.groupby('Date')['Amount'].sum().reset_index().rename(columns={'Date':'ds','Amount':'y'})
        m = Prophet(daily_seasonality=True)
        m.fit(daily)
        future = m.make_future_dataframe(periods=30)
        forecast = m.predict(future)
        fig = m.plot(forecast)
        st.pyplot(fig)
        st.metric("Predicted next 30 days", f"${forecast['yhat'][-30:].sum():.2f}")

with tabs[2]:
    st.header("Budget Chatbot (simple)")
    # simple rule-based chatbot; replace with API-backed model optionally
    user_msg = st.text_input("Ask for budgeting help")
    if st.button("Send"):
        # simple rules
        if "save" in user_msg.lower():
            st.info("Try saving 10% of your salary each month. Reduce non-essential spending by 5%.")
        elif "overspend" in user_msg.lower():
            st.warning("You're overspending. Track subscriptions and reduce dining out.")
        else:
            st.write("Try asking about 'save', 'overspend', or 'budget'.")

with tabs[3]:
    st.header("Export Report")
    if st.button("Generate PDF report"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Financial Report", ln=True, align='C')
        # add some lines, use real numbers from your app
        pdf.cell(200, 10, txt=f"Predicted spending (30d): ${1234:.2f}", ln=True)
        out_path = "report.pdf"
        pdf.output(out_path)
        with open(out_path, "rb") as f:
            st.download_button("Download Report PDF", f, file_name="report.pdf")
