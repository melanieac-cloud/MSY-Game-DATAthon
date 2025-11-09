# SMY Inventory Intelligence — Deploy Bundle

This bundle contains everything needed to deploy your Streamlit app.

## Files
- `msy_dashboard_app_pro.py` — main app file
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — UI theme (dark) and wide layout
- `README.md` — this guide

## Quick Deploy (Streamlit Community Cloud)
1. Create a GitHub repo: https://github.com/new  (name: `smy_inventory_intelligence`).
2. Click **Add file → Upload files**, then drag **all files from this zip** into GitHub and **Commit**.
3. Go to https://share.streamlit.io → **New app** → choose your repo.
4. Set **Main file path** to `msy_dashboard_app_pro.py` and click **Deploy**.
   Your live link will look like: `https://<username>-smy-inventory-intelligence.streamlit.app`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run msy_dashboard_app_pro.py
```
