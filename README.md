# E-Commerce Profitability Decision-Support Application

An interactive **Python + Streamlit** management decision-support web application for diagnosing e-commerce profitability drivers, reconciling sales/discounts/returns/costs, running what-if sensitivity scenarios, and goal-seeking target profit or margin levels.

## Key Capabilities

- **Session-Isolated CSV Upload**: Upload any compatible order CSV regardless of filename. Data is validated, cleaned in server memory, and isolated per user session (never written to disk or shared across sessions).
- **Financial Reconciliation**: Reconciles Gross Sales, Discounts, Booked Net Sales, Returned Revenue Reversals, Realized Net Revenue, Product COGS, Delivery Costs, and Return Handling Costs without double-counting.
- **Diagnostic Analytics**: Interactive filters and Plotly visualizations across Campaigns, Categories, Products, Sales Channels, Cities, Return Reasons, and Delivery Timeliness.
- **What-If & Sensitivity Analysis**: Simulate discount reductions (all orders or promotional campaigns only), return-rate reductions, unit cost improvements, delivery cost improvements, and return handling cost improvements, with configurable demand elasticity.
- **Goal-Seeking Solver**: Specify a target Contribution Profit (INR) or Contribution Margin (% of Realized Revenue) and find feasible intervention levels within your bounds, clearly distinguishing achieved targets, proven unattainable targets, and unfound solutions.

## Local Setup & Execution

### Python Environment
- Tested locally with **Python 3.15** (compatible with Python 3.11+ for cloud deployment).
- Create and use a project-specific virtual environment (`.venv`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run the Application Locally

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Deploying to Streamlit Community Cloud

1. Push this repository (without any `.csv` datasets, `.venv/`, or secrets) to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to your repository, branch `main`, and main file `app.py`.
3. Select a compatible Python version (3.11, 3.12, or 3.13) in Advanced Settings if desired.
4. Once deployed, upload a compatible order CSV directly in the browser UI.
