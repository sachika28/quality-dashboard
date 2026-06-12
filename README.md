# ⚙️ Manufacturing Quality Dashboard

An interactive web dashboard for analysing **Cp, Cpk, Pp, and Ppk** process capability metrics across factories, parameters, and weeks — built for the PC Business Group monthly batch & process data.

**🔗 Live Dashboard:** https://quality-dashboard-nq3t.onrender.com

---

## What This Does

Upload a monthly Excel file (with `Batch` and `Process` sheets) and instantly get:

- **📦 Batch Analysis** — weekly batch volumes, dosing accuracy, over/under consumption, Cpk pass/fail bar charts with click-to-drill-down, and a Pass/Fail summary table (Cp, Cpk, Pp, Ppk per Factory + Parameter)
- **⚙️ Process / Realtime Cpk** — process-level Cpk & Pp/Ppk trends by week, factory heatmaps
- **🔬 EDA & Insights** — correlation heatmap, distributions, box plots, pass/fail rates — with plain-English explanations for each chart

All charts respond to **multi-select Factory and Week filters** — compare multiple factories or weeks side by side.

---

## How to Use (For Anyone — No Setup Needed)

1. Open the live link above
2. Drag and drop your monthly `.xlsx` file into the upload box
   - File **must** contain a `Batch` sheet and a `Process` sheet in the same format/columns as the original
3. Use the **Factory** and **Week** dropdowns at the top to filter
4. Click any bar in the Cpk charts to see individual batch details below it
5. Switch between the 3 tabs to explore different views

---

## File Format Required

**Batch sheet** must include columns:
`Date Range, Factory, Universal_Parameter'26, Parameter, Line, Machine, SKU Name, #Batch, Dosing Accuracy %, Avg Cp, Avg Cpk, Avg Pp, Avg Ppk, Over/Under Consumption`

**Process sheet** must include columns:
`Date Range, Factory, Parameter, Machine, SKU Name, Avg_Cp, Avg_Cpk, Avg_Pp, Avg_Ppk`

The `Date Range` column should contain week labels (e.g. `27 Apr 26 - 03 May 26`) — weeks are auto-detected and numbered Week 1, 2, 3... in the dropdown.

---

## Running Locally

```bash
pip install -r requirements.txt
python dashboard_cleaned.py
```
Then open `http://127.0.0.1:8051`

---

## Project Files

| File | Purpose |
|---|---|
| `dashboard_cleaned.py` | Main Dash application |
| `clean_data.py` | Standalone script to clean raw Excel data (removes duplicates, outliers, missing rows) |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Pins Python version for deployment |
| `Procfile` | Tells Render how to run the app |

---

## Making Changes / Redeploying

1. Edit `dashboard_cleaned.py` locally and test with `python dashboard_cleaned.py`
2. Go to the GitHub repo → **Add file → Upload files** → upload the changed file → **Commit changes**
3. Render auto-redeploys within ~2 minutes — the live link stays the same

---

## Key Metrics Explained

| Metric | Meaning | Target |
|---|---|---|
| **Cp** | Process capability (potential) | ≥ 1.33 |
| **Cpk** | Process capability (actual, accounts for centering) | ≥ 1.33 |
| **Pp** | Process performance (long-term, potential) | ≥ 1.33 |
| **Ppk** | Process performance (long-term, actual) | ≥ 1.33 |

A value **≥ 1.33** = process meets quality target. **< 1.33** = fails (red in dashboard). **Negative values** = process mean is outside spec limits entirely.

---

## Notes

- Free hosting tier "sleeps" after 15 min idle — first load after that takes ~30 seconds
- All data processing happens in-browser/session — uploaded files are not permanently stored on the server
