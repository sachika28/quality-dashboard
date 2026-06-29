"""
Manufacturing Quality Dashboard — Upload Any Month
====================================================
Run: py dashboard_cleaned.py  →  http://127.0.0.1:8051
Upload any Excel file with Batch + Process sheets in same format.
"""

import base64
import io
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import dash
from dash import dcc, html, Input, Output, State, dash_table, ctx
import warnings
warnings.filterwarnings("ignore")

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    RF_AVAILABLE = True
except ImportError:
    RF_AVAILABLE = False

PORT = 8051

# ── COLOURS — Light theme with dark header ────────────────────────────────────
C = {
    "bg":      "#F4F6FA",   # page background — soft light gray-blue
    "card":    "#FFFFFF",   # card background — white
    "border":  "#E2E6EE",   # light borders
    "a1":      "#3B5FE0",   # primary indigo/blue accent
    "a2":      "#16A34A",   # pass green
    "a3":      "#DC2626",   # fail red
    "a4":      "#D97706",   # warning amber
    "text":    "#1B2333",   # near-black text on light bg
    "muted":   "#6B7280",   # secondary gray text
    "upload":  "#F0F3FB",   # light tint for upload box bg

    # Dark header strip
    "hdr_bg":   "#12162B",
    "hdr_text": "#F4F6FA",
    "hdr_muted":"#9AA3C0",
    "hdr_border":"#262C4A",
}

PL = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
          font=dict(color=C["text"], family="Inter, sans-serif"),
          margin=dict(l=30,r=20,t=40,b=30),
          legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
          xaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"]),
          yaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"]))

CARD = {"background":C["card"],"border":f"1px solid {C['border']}",
        "borderRadius":"12px","padding":"20px","marginBottom":"16px",
        "boxShadow":"0 1px 3px rgba(16,24,40,0.06), 0 1px 2px rgba(16,24,40,0.04)"}
KPI  = {**CARD,"textAlign":"left","flex":"1","minWidth":"150px","marginBottom":"0"}


BATCH_COLS = ["Date Range","Factory","Universal_Parameter'26","Parameter",
              "Line","Machine","SKU Name","#Batch","Dosing Accuracy %",
              "Avg Cp","Avg Cpk","Over/Under Consumption"]
PROC_COLS  = ["Date Range","Factory","Parameter","Machine","SKU Name",
              "Avg_Cp","Avg_Cpk","Avg_Pp","Avg_Ppk"]
EDA_COLS   = ["Avg Cp","Avg Cpk","Avg Pp","Avg Ppk","Dosing Accuracy %","#Batch"]

TAB_STYLE    = {"backgroundColor":C["card"],"color":C["muted"],
                "border":f"1px solid {C['border']}",
                "borderRadius":"8px 8px 0 0","padding":"10px 20px","fontWeight":600}
TAB_SELECTED = {**TAB_STYLE,"backgroundColor":C["a1"],"color":"#fff",
                "border":f"1px solid {C['a1']}"}
TABS_CONT    = {"backgroundColor":C["bg"],
                "borderBottom":f"2px solid {C['a1']}","marginBottom":"16px"}

EMPTY_FIG = go.Figure().update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#8B8FA8"),
    annotations=[dict(text="Upload a file to see this chart",
                      xref="paper", yref="paper", x=0.5, y=0.5,
                      showarrow=False, font=dict(size=14, color="#8B8FA8"))])

# ── DATA PROCESSING ───────────────────────────────────────────────────────────

def parse_upload(contents, filename):
    """Decode uploaded file and return (batch_df, proc_df, error_msg)"""
    try:
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string)
        xl = pd.ExcelFile(io.BytesIO(decoded))

        if "Batch" not in xl.sheet_names or "Process" not in xl.sheet_names:
            return None, None, f"❌ File must have 'Batch' and 'Process' sheets. Found: {xl.sheet_names}"

        df_batch = xl.parse("Batch")
        df_proc  = xl.parse("Process")
        return df_batch, df_proc, None
    except Exception as e:
        return None, None, f"❌ Error reading file: {str(e)}"


def prep_batch(df_batch):
    """Clean and prep batch dataframe, auto-detect weeks"""
    b = df_batch.copy()
    b = b[b["Date Range"].notna()]
    b = b[~b["Date Range"].astype(str).str.startswith("Applied")]

    for col in ["Avg Pp","Avg Ppk","Avg Cp","Avg Cpk",
                "Avg Sigma","Avg LSL","Dosing Accuracy %","#Batch"]:
        if col in b.columns:
            b[col] = pd.to_numeric(b[col], errors="coerce")

    # Auto-detect weeks from data, sorted chronologically (not alphabetically)
    raw_weeks = b["Date Range"].dropna().unique().tolist()
    def _week_start(w):
        try:
            start = str(w).split("-")[0].strip()
            return pd.to_datetime(start, format="%d %b %y", errors="coerce")
        except Exception:
            return pd.NaT
    weeks = sorted(raw_weeks, key=lambda w: (_week_start(w) is pd.NaT, _week_start(w)))
    b["Week"] = pd.Categorical(b["Date Range"], categories=weeks, ordered=True)
    return b, weeks


def prep_proc(df_proc, weeks):
    """Clean and prep process dataframe"""
    p = df_proc.copy()
    p = p[p["Date Range"].notna()]
    for col in ["Avg_Pp","Avg_Ppk","Avg_Cp","Avg_Cpk"]:
        if col in p.columns:
            p[col] = pd.to_numeric(p[col], errors="coerce")
    p["Week"] = pd.Categorical(p["Date Range"], categories=weeks, ordered=True)
    return p


def clean_batch_data(b):
    """Apply same cleaning rules as clean_data.py: missing key metrics,
    duplicates, and outliers (3xIQR) on Avg Cpk & Dosing Accuracy %."""
    stats = {"initial": len(b)}

    # 1. Drop rows where ALL quality metrics are missing
    key_cols = [c for c in ["Avg Cp","Avg Cpk","Avg Pp","Avg Ppk"] if c in b.columns]
    before = len(b)
    if key_cols:
        b = b.dropna(subset=key_cols, how="all")
    stats["missing_removed"] = before - len(b)

    # 2. Duplicates
    dup_cols = [c for c in ["Date Range","Factory","Parameter","Machine","SKU Name"] if c in b.columns]
    before = len(b)
    if dup_cols:
        b = b.drop_duplicates(subset=dup_cols, keep="first")
    stats["duplicates_removed"] = before - len(b)

    # 3. Outliers on Avg Cpk (lower-fence, 3xIQR)
    stats["cpk_outliers_removed"] = 0
    if "Avg Cpk" in b.columns and b["Avg Cpk"].notna().sum() > 0:
        Q1, Q3 = b["Avg Cpk"].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        lo = Q1 - 3 * IQR
        before = len(b)
        b = b[(b["Avg Cpk"] >= lo) | b["Avg Cpk"].isna()]
        stats["cpk_outliers_removed"] = before - len(b)

    # 4. Outliers on Dosing Accuracy % (both fences, 3xIQR)
    stats["dosing_outliers_removed"] = 0
    if "Dosing Accuracy %" in b.columns and b["Dosing Accuracy %"].notna().sum() > 0:
        Q1d, Q3d = b["Dosing Accuracy %"].quantile([0.25, 0.75])
        IQRd = Q3d - Q1d
        lod, hid = Q1d - 3*IQRd, Q3d + 3*IQRd
        before = len(b)
        b = b[((b["Dosing Accuracy %"] >= lod) & (b["Dosing Accuracy %"] <= hid))
              | b["Dosing Accuracy %"].isna()]
        stats["dosing_outliers_removed"] = before - len(b)

    stats["final"] = len(b)
    return b, stats


def clean_proc_data(p):
    """Same cleaning rules applied to Process sheet."""
    stats = {"initial": len(p)}

    key_cols = [c for c in ["Avg_Cp","Avg_Cpk","Avg_Pp","Avg_Ppk"] if c in p.columns]
    before = len(p)
    if key_cols:
        p = p.dropna(subset=key_cols, how="all")
    stats["missing_removed"] = before - len(p)

    dup_cols = [c for c in ["Date Range","Factory","Parameter","Machine","SKU Name"] if c in p.columns]
    before = len(p)
    if dup_cols:
        p = p.drop_duplicates(subset=dup_cols, keep="first")
    stats["duplicates_removed"] = before - len(p)

    stats["cpk_outliers_removed"] = 0
    if "Avg_Cpk" in p.columns and p["Avg_Cpk"].notna().sum() > 0:
        Q1, Q3 = p["Avg_Cpk"].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        lo = Q1 - 3 * IQR
        before = len(p)
        p = p[(p["Avg_Cpk"] >= lo) | p["Avg_Cpk"].isna()]
        stats["cpk_outliers_removed"] = before - len(p)

    stats["final"] = len(p)
    return p, stats


def filter_data(df, factory, week):
    d = df.copy()
    # Normalize to lists
    if factory is None:
        factory = ["All"]
    elif not isinstance(factory, list):
        factory = [factory]
    if week is None:
        week = ["All"]
    elif not isinstance(week, list):
        week = [week]

    if factory and "All" not in factory:
        d = d[d["Factory"].isin(factory)]
    if week and "All" not in week:
        d = d[d["Week"].isin(week)]
    return d


# ── FIGURE BUILDERS ───────────────────────────────────────────────────────────

def fig_batches_per_week(batch, f, w):
    d = filter_data(batch, f, w)
    g = d.dropna(subset=["Week"]).groupby("Week",observed=True)["#Batch"].sum().reset_index().sort_values("Week")
    if g.empty: return EMPTY_FIG
    fig = go.Figure(go.Bar(x=g["Week"],y=g["#Batch"],marker_color=C["a1"],
                           text=g["#Batch"].apply(lambda v:f"{int(v):,}"),textposition="outside"))
    fig.update_layout(**PL, title="Total Batches Processed per Week")
    return fig

def fig_over_under(batch, f, w):
    d = filter_data(batch, f, w)
    g = d.dropna(subset=["Week"]).groupby(["Week","Over/Under Consumption"],observed=True).size().reset_index(name="Count")
    if g.empty: return EMPTY_FIG
    fig = px.bar(g,x="Week",y="Count",color="Over/Under Consumption",barmode="stack",
                 title="Over vs Under Consumption per Week",
                 color_discrete_map={"Over":C["a4"],"Under":C["a1"]})
    fig.update_layout(**PL)
    return fig

def fig_dosing_accuracy(batch, f, w):
    d = filter_data(batch, f, w)
    col = "Universal_Parameter'26"
    if col not in d.columns: return EMPTY_FIG
    g = d.dropna(subset=["Week"]).groupby(["Week",col],observed=True)["Dosing Accuracy %"].mean().reset_index()
    if g.empty: return EMPTY_FIG
    fig = px.bar(g,x="Week",y="Dosing Accuracy %",color=col,barmode="group",
                 title="Average Dosing Accuracy % by Week & Parameter",
                 color_discrete_sequence=px.colors.qualitative.Pastel)
    fig.update_layout(**PL)
    fig.add_hline(y=0,line_dash="dash",line_color=C["muted"],opacity=0.5)
    return fig

def fig_factory_pp_ppk(batch, f, w):
    d = filter_data(batch, f, w).dropna(subset=["Avg Pp","Avg Ppk","Factory"])
    if d.empty: return EMPTY_FIG
    grp = d.groupby("Factory",observed=True).agg(
        Total   =("Avg Pp","count"),
        Pp_pass =("Avg Pp", lambda x:(x>=1.33).sum()),
        Ppk_pass=("Avg Ppk",lambda x:(x>=1.33).sum()),
    ).reset_index()
    grp["Pp_pct"]  = (grp["Pp_pass"]  / grp["Total"] * 100).round(1)
    grp["Ppk_pct"] = (grp["Ppk_pass"] / grp["Total"] * 100).round(1)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Pp ≥ 1.33 %",x=grp["Factory"],y=grp["Pp_pct"],
                         marker_color=C["a2"],text=grp["Pp_pct"].apply(lambda v:f"{v}%"),textposition="outside"))
    fig.add_trace(go.Bar(name="Ppk ≥ 1.33 %",x=grp["Factory"],y=grp["Ppk_pct"],
                         marker_color=C["a4"],text=grp["Ppk_pct"].apply(lambda v:f"{v}%"),textposition="outside"))
    fig.add_hline(y=50,line_dash="dash",line_color=C["a3"],
                  annotation_text="50% target",annotation_font_color=C["a3"])
    if isinstance(w, list) and "All" not in (w or ["All"]):
        week_lbl = f" [{', '.join(w)}]"
    else:
        week_lbl = " [All Weeks]"
    fig.update_layout(**PL,barmode="group",title=f"Factory-wise Pp & Ppk Compliance (≥1.33){week_lbl}")
    return fig

def fig_batch_cpk_bar(batch, f, w):
    d = filter_data(batch, f, w)
    col = "Universal_Parameter'26"
    if col not in d.columns: return EMPTY_FIG
    g = d.dropna(subset=["Avg Cpk",col,"Factory"])
    g = g.groupby(["Factory",col],observed=True)["Avg Cpk"].mean().reset_index()
    if g.empty: return EMPTY_FIG
    g["Status"] = g["Avg Cpk"].apply(lambda v:"✅ Pass (≥1.33)" if v>=1.33 else "❌ Fail (<1.33)")
    g["Avg Cpk"] = g["Avg Cpk"].round(2)
    g["Label"]   = g["Factory"]+" · "+g[col]
    fig = px.bar(g.sort_values("Avg Cpk"),x="Avg Cpk",y="Label",orientation="h",
                 color="Status",
                 color_discrete_map={"✅ Pass (≥1.33)":C["a2"],"❌ Fail (<1.33)":C["a3"]},
                 title="Batch Avg Cpk by Factory & Parameter — click a bar for details",
                 custom_data=["Factory",col])
    fig.add_vline(x=1.33,line_dash="dot",line_color=C["a4"],
                  annotation_text="Target 1.33",annotation_font_color=C["a4"])
    layout = {**PL,"margin":dict(l=180,r=20,t=50,b=30),"height":520}
    fig.update_layout(**layout)
    return fig

def fig_batch_heatmap(batch, f, w):
    d = filter_data(batch, f, w)
    col = "Universal_Parameter'26"
    if col not in d.columns: return EMPTY_FIG
    d = d.dropna(subset=["Avg Cpk",col,"Week"])
    pivot = d.pivot_table(index=col,columns="Week",values="Avg Cpk",aggfunc="mean",observed=True).round(2)
    if pivot.empty: return EMPTY_FIG
    fig = go.Figure(go.Heatmap(
        z=pivot.values,x=[str(c) for c in pivot.columns],y=pivot.index.tolist(),
        colorscale="RdYlGn",zmid=1.33,
        text=[[f"{v:.2f}" if not np.isnan(v) else "" for v in row] for row in pivot.values],
        texttemplate="%{text}",colorbar=dict(title="Avg Cpk")))
    layout = {**PL,"margin":dict(l=140,r=20,t=40,b=100)}
    fig.update_layout(**layout,title="Batch Avg Cpk Heatmap: Parameter × Week")
    return fig

def build_pass_fail_summary(batch, f, w):
    """Per Factory + Parameter: count of batches passing/failing Cp, Cpk, Pp, Ppk (>=1.33)."""
    d = filter_data(batch, f, w)
    col = "Universal_Parameter'26"
    needed = ["Factory", col, "Avg Cp","Avg Cpk","Avg Pp","Avg Ppk"]
    avail  = [c for c in needed if c in d.columns]
    if col not in d.columns or "Factory" not in d.columns:
        return [], []
    d = d.dropna(subset=["Factory", col], how="any")
    if d.empty:
        return [], []

    rows = []
    for (factory, param), g in d.groupby(["Factory", col], observed=True):
        row = {"Factory": factory, "Parameter": param, "Total Batches": len(g)}
        for metric, label in [("Avg Cp","Cp"), ("Avg Cpk","Cpk"), ("Avg Pp","Pp"), ("Avg Ppk","Ppk")]:
            if metric in g.columns:
                vals = g[metric].dropna()
                passed = int((vals >= 1.33).sum())
                failed = int((vals < 1.33).sum())
                row[f"{label} Pass"] = passed
                row[f"{label} Fail"] = failed
            else:
                row[f"{label} Pass"] = "-"
                row[f"{label} Fail"] = "-"
        rows.append(row)

    cols = ["Factory","Parameter","Total Batches",
            "Cp Pass","Cp Fail","Cpk Pass","Cpk Fail","Pp Pass","Pp Fail","Ppk Pass","Ppk Fail"]
    columns = [{"name": c, "id": c} for c in cols]
    rows = sorted(rows, key=lambda r: (r["Factory"], r["Parameter"]))
    return rows, columns


def fig_proc_cpk_trend(proc, f, w):
    d = filter_data(proc, f, w)
    g = d.dropna(subset=["Week"]).groupby("Week",observed=True)["Avg_Cpk"].mean().reset_index().sort_values("Week")
    if g.empty: return EMPTY_FIG
    fig = go.Figure(go.Scatter(x=g["Week"],y=g["Avg_Cpk"].round(2),
                               mode="lines+markers+text",text=g["Avg_Cpk"].round(2),
                               textposition="top center",
                               line=dict(color=C["a2"],width=2),marker=dict(size=8,color=C["a2"])))
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a4"],annotation_text="Target 1.33")
    fig.add_hline(y=0,line_dash="dash",line_color=C["a3"],opacity=0.5)
    fig.update_layout(**PL,title="Avg Process Cpk Trend by Week")
    return fig

def fig_proc_pp_trend(proc, f, w):
    d = filter_data(proc, f, w)
    g = d.dropna(subset=["Week"]).groupby("Week",observed=True)[["Avg_Pp","Avg_Ppk"]].mean().reset_index().sort_values("Week")
    if g.empty: return EMPTY_FIG
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Week"],y=g["Avg_Pp"].round(2),mode="lines+markers",
                             name="Avg Pp",line=dict(color=C["a1"],width=2),marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=g["Week"],y=g["Avg_Ppk"].round(2),mode="lines+markers",
                             name="Avg Ppk",line=dict(color=C["a4"],width=2),marker=dict(size=7)))
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a2"],annotation_text="Target 1.33")
    fig.update_layout(**PL,title="Process Avg Pp & Ppk Trend by Week")
    return fig

def fig_proc_cpk_bar(proc, f, w):
    d = filter_data(proc, f, w)
    g = d.dropna(subset=["Avg_Cpk","Parameter","Factory"])
    g = g.groupby(["Factory","Parameter"],observed=True)["Avg_Cpk"].mean().reset_index()
    if g.empty: return EMPTY_FIG
    g["Status"]  = g["Avg_Cpk"].apply(lambda v:"✅ Pass (≥1.33)" if v>=1.33 else "❌ Fail (<1.33)")
    g["Avg_Cpk"] = g["Avg_Cpk"].round(2)
    g["Label"]   = g["Factory"]+" · "+g["Parameter"]
    fig = px.bar(g.sort_values("Avg_Cpk"),x="Avg_Cpk",y="Label",orientation="h",
                 color="Status",
                 color_discrete_map={"✅ Pass (≥1.33)":C["a2"],"❌ Fail (<1.33)":C["a3"]},
                 title="Process Avg Cpk by Factory & Parameter — click a bar for details",
                 custom_data=["Factory","Parameter"])
    fig.add_vline(x=1.33,line_dash="dot",line_color=C["a4"],
                  annotation_text="Target 1.33",annotation_font_color=C["a4"])
    layout = {**PL,"margin":dict(l=220,r=20,t=50,b=30),"height":600}
    fig.update_layout(**layout)
    return fig

def fig_proc_heatmap(proc, f, w):
    d = filter_data(proc, f, w)
    d = d.dropna(subset=["Avg_Cpk","Factory","Week"])
    pivot = d.pivot_table(index="Factory",columns="Week",values="Avg_Cpk",aggfunc="mean",observed=True).round(2)
    if pivot.empty: return EMPTY_FIG
    fig = go.Figure(go.Heatmap(
        z=pivot.values,x=[str(c) for c in pivot.columns],y=pivot.index.tolist(),
        colorscale="RdYlGn",zmid=1.33,
        text=[[f"{v:.2f}" if not np.isnan(v) else "" for v in row] for row in pivot.values],
        texttemplate="%{text}",colorbar=dict(title="Avg Cpk")))
    layout = {**PL,"margin":dict(l=140,r=20,t=40,b=100)}
    fig.update_layout(**layout,title="Process Avg Cpk Heatmap: Factory × Week")
    return fig

def fig_pass_fail_pie(batch, f, w):
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk"])
    if d.empty: return EMPTY_FIG
    passed = (d["Avg Cpk"] >= 1.33).sum()
    failed = (d["Avg Cpk"] <  1.33).sum()
    fig = go.Figure(go.Pie(
        labels=["✅ Pass (Cpk ≥ 1.33)","❌ Fail (Cpk < 1.33)"],
        values=[passed, failed],
        marker_colors=[C["a2"],C["a3"]],
        hole=0.45, textinfo="label+percent"))
    layout = {**PL,"margin":dict(l=20,r=20,t=50,b=20)}
    fig.update_layout(**layout,title="🥧 Overall Batch Pass / Fail Rate")
    return fig

def fig_missing_values(batch, f, w):
    d = filter_data(batch, f, w)
    miss = (d.isnull().sum() / len(d) * 100).round(1)
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        return go.Figure().update_layout(**PL,title="✅ No missing values found")
    fig = go.Figure(go.Bar(
        x=miss.values, y=miss.index.tolist(), orientation="h",
        marker_color=[C["a3"] if v>20 else C["a4"] if v>5 else C["a2"] for v in miss.values],
        text=[f"{v}%" for v in miss.values], textposition="outside"))
    layout = {**PL,"margin":dict(l=160,r=60,t=40,b=30)}
    fig.update_layout(**layout,title="🕳️ Missing Values % by Column")
    return fig

def fig_corr_heatmap(batch, f, w):
    d = filter_data(batch, f, w)
    cols = [c for c in EDA_COLS if c in d.columns]
    d = d[cols].dropna()
    if d.empty or len(d) < 3: return EMPTY_FIG
    corr = d.corr().round(2)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.columns.tolist(),
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=corr.values.round(2), texttemplate="%{text}",
        colorbar=dict(title="Correlation")))
    layout = {**PL,"margin":dict(l=120,r=20,t=60,b=80),"height":420}
    fig.update_layout(**layout,title="🔗 Correlation Heatmap")
    return fig

def fig_cpk_distribution(batch, f, w):
    col = "Universal_Parameter'26"
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk"])
    if d.empty: return EMPTY_FIG
    color_col = col if col in d.columns else None
    fig = px.histogram(d, x="Avg Cpk", color=color_col,
                       nbins=40, barmode="overlay", opacity=0.7,
                       title="📊 Cpk Distribution",
                       color_discrete_sequence=px.colors.qualitative.Bold)
    fig.add_vline(x=1.33,line_dash="dot",line_color=C["a4"],
                  annotation_text="Target 1.33",annotation_font_color=C["a4"])
    fig.add_vline(x=0,line_dash="dash",line_color=C["a3"],opacity=0.6)
    fig.update_layout(**PL)
    return fig

def fig_pass_fail_by_factory(batch, f, w):
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk","Factory"]).copy()
    if d.empty: return EMPTY_FIG
    d["Status"] = d["Avg Cpk"].apply(lambda v:"Pass" if v>=1.33 else "Fail")
    g = d.groupby(["Factory","Status"],observed=True).size().reset_index(name="Count")
    fig = px.bar(g,x="Factory",y="Count",color="Status",barmode="stack",
                 title="🏭 Pass vs Fail Count by Factory",
                 color_discrete_map={"Pass":C["a2"],"Fail":C["a3"]})
    fig.update_layout(**PL)
    return fig

def fig_boxplot_factory(batch, f, w):
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk","Factory"])
    if d.empty: return EMPTY_FIG
    fig = px.box(d, x="Factory", y="Avg Cpk", color="Factory",
                 title="📦 Cpk Spread by Factory",
                 color_discrete_sequence=px.colors.qualitative.Pastel, points="outliers")
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a4"],annotation_text="Target 1.33")
    fig.add_hline(y=0,line_dash="dash",line_color=C["a3"],opacity=0.5)
    fig.update_layout(**PL,showlegend=False)
    return fig

def fig_boxplot_param(batch, f, w):
    col = "Universal_Parameter'26"
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk"])
    if d.empty or col not in d.columns: return EMPTY_FIG
    fig = px.box(d, x=col, y="Avg Cpk", color=col,
                 title="🧪 Cpk Spread by Parameter",
                 color_discrete_sequence=[C["a1"],C["a2"],C["a4"],C["a3"]], points="outliers")
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a4"],annotation_text="Target 1.33")
    fig.add_hline(y=0,line_dash="dash",line_color=C["a3"],opacity=0.5)
    fig.update_layout(**PL,showlegend=False)
    return fig

def fig_dosing_vs_cpk(batch, f, w):
    col = "Universal_Parameter'26"
    d = filter_data(batch, f, w).dropna(subset=["Dosing Accuracy %","Avg Cpk"])
    if d.empty: return EMPTY_FIG
    color_col = col if col in d.columns else None
    fig = px.scatter(d, x="Dosing Accuracy %", y="Avg Cpk", color=color_col,
                     hover_data=["Factory","Parameter","Date Range"] if "Parameter" in d.columns else None,
                     title="🎯 Dosing Accuracy vs Cpk",
                     color_discrete_sequence=px.colors.qualitative.Bold, opacity=0.7)
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a4"],annotation_text="Target Cpk 1.33")
    fig.update_layout(**PL)
    return fig

def fig_cp_vs_cpk(batch, f, w):
    d = filter_data(batch, f, w).dropna(subset=["Avg Cp","Avg Cpk","Factory"])
    if d.empty: return EMPTY_FIG
    fig = px.scatter(d, x="Avg Cp", y="Avg Cpk", color="Factory",
                     title="⚖️ Cp vs Cpk — gap means process is off-centre",
                     color_discrete_sequence=px.colors.qualitative.Pastel, opacity=0.8)
    fig.add_hline(y=1.33,line_dash="dot",line_color=C["a4"],opacity=0.7)
    fig.add_vline(x=1.33,line_dash="dot",line_color=C["a4"],opacity=0.7)
    max_val = float(d[["Avg Cp","Avg Cpk"]].max().max())
    fig.add_trace(go.Scatter(x=[0,max_val],y=[0,max_val],mode="lines",
                             name="Cp = Cpk",line=dict(color=C["a2"],dash="dot",width=1)))
    fig.update_layout(**PL)
    return fig

# ── ROOT CAUSE — RANDOM FOREST ────────────────────────────────────────────────

RF_FEATURES = ["Factory", "Universal_Parameter'26", "Week", "Dosing Accuracy %", "Avg Cp", "#Batch"]

def build_rf_model(batch):
    """Train a Random Forest to predict Cpk pass/fail. Returns (importance_df, accuracy, n_samples) or None."""
    if not RF_AVAILABLE:
        return None, 0, 0
    col_param = "Universal_Parameter'26"
    needed = ["Avg Cpk", "Factory", col_param, "Date Range"]
    for c in needed:
        if c not in batch.columns:
            return None, 0, 0

    d = batch.dropna(subset=["Avg Cpk", "Factory", col_param]).copy()
    if len(d) < 20:
        return None, 0, 0

    # Target: Pass (1) or Fail (0)
    d["_target"] = (d["Avg Cpk"] >= 1.33).astype(int)

    # Build feature matrix — encode categoricals, keep numerics
    X_parts = {}

    # Categorical features — label encode
    cat_feats = ["Factory", col_param, "Date Range"]
    encoders = {}
    for col in cat_feats:
        if col in d.columns:
            le = LabelEncoder()
            X_parts[col] = le.fit_transform(d[col].astype(str))
            encoders[col] = le

    # Numeric features
    num_feats = ["Dosing Accuracy %", "Avg Cp", "#Batch"]
    for col in num_feats:
        if col in d.columns:
            vals = pd.to_numeric(d[col], errors="coerce").fillna(0)
            X_parts[col] = vals.values

    if len(X_parts) < 2:
        return None, 0, 0

    import numpy as np
    X = np.column_stack(list(X_parts.values()))
    y = d["_target"].values
    feat_names = list(X_parts.keys())

    # Friendly display names
    friendly = {
        "Factory": "Factory",
        col_param: "Parameter Type",
        "Date Range": "Week",
        "Dosing Accuracy %": "Dosing Accuracy %",
        "Avg Cp": "Avg Cp",
        "#Batch": "Batch Volume",
    }

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y if y.sum() > 5 else None
        )
        rf = RandomForestClassifier(n_estimators=100, max_depth=5,
                                     min_samples_split=4, random_state=42)
        rf.fit(X_train, y_train)
        acc = round(accuracy_score(y_test, rf.predict(X_test)) * 100, 1)

        imp_df = pd.DataFrame({
            "Feature": [friendly.get(f, f) for f in feat_names],
            "Importance": (rf.feature_importances_ * 100).round(1),
        }).sort_values("Importance", ascending=True)

        return imp_df, acc, len(d)
    except Exception:
        return None, 0, 0


def fig_rf_importance(batch, f, w):
    """Feature importance bar chart from Random Forest."""
    if not RF_AVAILABLE:
        fig = go.Figure()
        fig.update_layout(**PL, title="🤖 Feature Importance — scikit-learn not installed",
                          annotations=[dict(text="Run: pip install scikit-learn",
                                           xref="paper", yref="paper", x=0.5, y=0.5,
                                           showarrow=False, font=dict(size=14))])
        return fig, 0, 0

    d = filter_data(batch, f, w)
    imp_df, acc, n = build_rf_model(d)

    if imp_df is None or imp_df.empty:
        fig = go.Figure()
        fig.update_layout(**PL, title="🤖 Feature Importance — not enough data",
                          annotations=[dict(text="Need ≥20 rows with valid Cpk to train model",
                                           xref="paper", yref="paper", x=0.5, y=0.5,
                                           showarrow=False, font=dict(size=13))])
        return fig, 0, 0

    colors = [C["a2"] if v >= 20 else C["a1"] if v >= 10 else C["muted"]
              for v in imp_df["Importance"]]

    fig = go.Figure(go.Bar(
        x=imp_df["Importance"], y=imp_df["Feature"],
        orientation="h", marker_color=colors,
        text=[f"{v}%" for v in imp_df["Importance"]],
        textposition="outside",
    ))
    fig.add_vline(x=20, line_dash="dot", line_color=C["a4"],
                  annotation_text="High impact (20%)", annotation_font_color=C["a4"])
    layout = {**PL, "margin": dict(l=160, r=60, t=50, b=30), "height": 380}
    fig.update_layout(**layout,
                      xaxis_title="Importance % (contribution to predicting Cpk Pass/Fail)",
                      title=f"🤖 Root Cause: What Predicts Cpk Pass/Fail?  |  Model accuracy: {acc}%  |  n={n} batches")
    return fig, acc, n


def fig_rf_factory_pred(batch, f, w):
    """Predicted pass probability per factory based on the RF model."""
    if not RF_AVAILABLE:
        return EMPTY_FIG

    d_full = batch.copy()
    col_param = "Universal_Parameter'26"
    needed = ["Avg Cpk", "Factory", col_param]
    for c in needed:
        if c not in d_full.columns:
            return EMPTY_FIG

    d_full_clean = d_full.dropna(subset=["Avg Cpk", "Factory", col_param]).copy()
    if len(d_full_clean) < 20:
        return EMPTY_FIG

    # Train on full data
    imp_df, acc, n = build_rf_model(d_full_clean)
    if imp_df is None:
        return EMPTY_FIG

    # Actual pass rate per factory (for filtered data)
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk", "Factory"])
    if d.empty:
        return EMPTY_FIG

    grp = d.groupby("Factory", observed=True).agg(
        Total=("Avg Cpk", "count"),
        Actual_Pass=("Avg Cpk", lambda x: (x >= 1.33).sum()),
    ).reset_index()
    grp["Actual_Pct"] = (grp["Actual_Pass"] / grp["Total"] * 100).round(1)
    grp = grp.sort_values("Actual_Pct")

    fig = go.Figure(go.Bar(
        x=grp["Actual_Pct"], y=grp["Factory"],
        orientation="h",
        marker_color=[C["a2"] if v >= 50 else C["a3"] if v < 25 else C["a4"]
                      for v in grp["Actual_Pct"]],
        text=[f"{v}%" for v in grp["Actual_Pct"]], textposition="outside",
    ))
    fig.add_vline(x=50, line_dash="dot", line_color=C["a4"],
                  annotation_text="50% target", annotation_font_color=C["a4"])
    layout = {**PL, "margin": dict(l=150, r=60, t=50, b=30), "height": 350}
    fig.update_layout(**layout,
                      xaxis_title="Actual Cpk Pass Rate %",
                      title="🏭 Factory Cpk Pass Rate (ranked worst → best)")
    return fig


def generate_insight_text(imp_df, batch, f, w):
    """Generate a plain-English root cause summary."""
    if imp_df is None or imp_df.empty:
        return "Upload data and select filters to generate insights."

    top = imp_df.sort_values("Importance", ascending=False).iloc[0]
    second = imp_df.sort_values("Importance", ascending=False).iloc[1] if len(imp_df) > 1 else None

    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk", "Factory"])
    if d.empty:
        return "No data for selected filters."

    # Worst factory
    fact_grp = d.groupby("Factory", observed=True)["Avg Cpk"].apply(
        lambda x: (x >= 1.33).mean() * 100
    ).sort_values()
    worst_factory = fact_grp.index[0] if len(fact_grp) > 0 else "Unknown"
    worst_pct = round(fact_grp.iloc[0], 1) if len(fact_grp) > 0 else 0
    best_factory = fact_grp.index[-1] if len(fact_grp) > 0 else "Unknown"
    best_pct = round(fact_grp.iloc[-1], 1) if len(fact_grp) > 0 else 0

    # Worst parameter
    col_p = "Universal_Parameter'26"
    param_grp = d.groupby(col_p, observed=True)["Avg Cpk"].apply(
        lambda x: (x >= 1.33).mean() * 100
    ).sort_values() if col_p in d.columns else pd.Series()
    worst_param = param_grp.index[0] if len(param_grp) > 0 else "Unknown"
    worst_param_pct = round(param_grp.iloc[0], 1) if len(param_grp) > 0 else 0

    lines = [
        f"**Top driver:** {top['Feature']} accounts for {top['Importance']}% of what predicts whether a batch passes or fails Cpk.",
    ]
    if second is not None:
        lines.append(f"**Second driver:** {second['Feature']} contributes {second['Importance']}%.")

    lines.append(f"**Worst factory:** {worst_factory} — only {worst_pct}% of its batches pass Cpk (target: ≥50%). "
                 f"{best_factory} is the best at {best_pct}%.")
    lines.append(f"**Worst parameter:** {worst_param} has the lowest pass rate at {worst_param_pct}%.")
    lines.append(f"**Recommendation:** Focus improvement efforts on {worst_factory} factory's {worst_param} "
                 f"dosing process — this combination has the highest likelihood of driving overall Cpk improvement.")
    return lines


# ── GOLDEN BATCH FINDER ───────────────────────────────────────────────────────

GOLDEN_COLS = ["Date Range","Factory","Universal_Parameter'26","Parameter",
               "Machine","SKU Name","#Batch","Dosing Accuracy %","Avg Cp","Avg Cpk","Avg Pp","Avg Ppk"]

def get_golden_batches(batch, f, w, pct=15):
    """Return (golden_df, failing_df, threshold_cpk) for the top pct% by Avg Cpk."""
    d = filter_data(batch, f, w).dropna(subset=["Avg Cpk"]).copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), 0.0
    thresh = d["Avg Cpk"].quantile(1 - pct / 100)
    golden  = d[d["Avg Cpk"] >= thresh].copy()
    failing = d[d["Avg Cpk"] <  thresh].copy()
    return golden, failing, round(thresh, 3)


def golden_range_card(label, golden_col, failing_col, unit="", color="#D97706"):
    """Single KPI-style card comparing golden vs failing range."""
    g_vals = golden_col.dropna()
    f_vals = failing_col.dropna()
    if g_vals.empty:
        return html.Div()
    g_lo, g_hi = round(g_vals.min(), 3), round(g_vals.max(), 3)
    f_avg = round(f_vals.mean(), 3) if not f_vals.empty else "—"
    return html.Div([
        html.Div(style={"height":"3px","background":color,
                        "borderRadius":"3px","marginBottom":"10px"}),
        html.P(label, style={"color":C["muted"],"fontSize":"11px","margin":"0 0 4px 0",
                              "textTransform":"uppercase","letterSpacing":"1px","fontWeight":600}),
        html.H3(f"{g_lo}{unit} → {g_hi}{unit}",
                style={"color":color,"margin":"0 0 4px 0","fontSize":"18px","fontWeight":800,
                       "fontFamily":"'JetBrains Mono', monospace"}),
        html.P(f"Failing avg: {f_avg}{unit}",
               style={"color":C["muted"],"fontSize":"11px","margin":0}),
    ], style={**KPI, "borderLeft":f"3px solid {color}"})


def fig_golden_compare(golden, failing):
    """Side-by-side box comparison of Cpk, Cp, Dosing Accuracy for golden vs failing."""
    if golden.empty:
        return EMPTY_FIG

    metrics = [m for m in ["Avg Cpk","Avg Cp","Dosing Accuracy %"] if m in golden.columns]
    if not metrics:
        return EMPTY_FIG

    fig = go.Figure()
    for metric in metrics:
        g_vals = golden[metric].dropna()
        f_vals = failing[metric].dropna() if not failing.empty else pd.Series()
        fig.add_trace(go.Box(y=g_vals, name=f"🥇 {metric}",
                             marker_color="#D97706", boxmean=True,
                             legendgroup=metric))
        if not f_vals.empty:
            fig.add_trace(go.Box(y=f_vals, name=f"❌ {metric}",
                                 marker_color=C["a3"], boxmean=True,
                                 legendgroup=metric))

    fig.update_layout(**PL, title="Golden vs Failing — Key Metric Distributions",
                      boxmode="group")
    return fig


def fig_golden_factory(golden, batch, f, w):
    """How many golden batches came from each factory."""
    if golden.empty or "Factory" not in golden.columns:
        return EMPTY_FIG
    d_all = filter_data(batch, f, w).dropna(subset=["Avg Cpk","Factory"])
    total  = d_all.groupby("Factory", observed=True).size().reset_index(name="Total")
    g_cnt  = golden.groupby("Factory", observed=True).size().reset_index(name="Golden")
    merged = total.merge(g_cnt, on="Factory", how="left").fillna(0)
    merged["Golden Pct"] = (merged["Golden"] / merged["Total"] * 100).round(1)
    merged = merged.sort_values("Golden Pct")

    fig = go.Figure(go.Bar(
        x=merged["Golden Pct"], y=merged["Factory"],
        orientation="h",
        marker_color=["#D97706" if v >= 20 else C["a1"] if v >= 10 else C["muted"]
                      for v in merged["Golden Pct"]],
        text=[f"{v}%" for v in merged["Golden Pct"]],
        textposition="outside",
    ))
    fig.update_layout(**PL, xaxis_title="% of factory's batches that are Golden",
                      title="🏭 Golden Batch Share by Factory", height=350)
    fig.update_layout(margin=dict(l=150, r=60, t=50, b=30))
    return fig


# ── APP ───────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="Quality Dashboard")
server = app.server

app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; }
            html, body {
                background: #F4F6FA !important;
                font-family: 'Inter', -apple-system, sans-serif !important;
            }
            ::-webkit-scrollbar { width: 10px; height: 10px; }
            ::-webkit-scrollbar-track { background: #F4F6FA; }
            ::-webkit-scrollbar-thumb { background: #C9D0E0; border-radius: 6px; }
            ::-webkit-scrollbar-thumb:hover { background: #A9B2C9; }

            /* ── Dropdowns (Dash dcc.Dropdown uses react-select v1 classnames) ── */
            .dark-dropdown .Select-control {
                background-color: #FFFFFF !important;
                border: 1.5px solid #E2E6EE !important;
                border-radius: 8px !important;
                min-height: 40px !important;
                box-shadow: none !important;
            }
            .dark-dropdown .Select-control:hover { border-color: #3B5FE0 !important; }
            .dark-dropdown.is-open .Select-control { border-color: #3B5FE0 !important; }
            .dark-dropdown .Select-placeholder,
            .dark-dropdown .Select-value-label,
            .dark-dropdown .Select-input > input {
                color: #1B2333 !important;
            }
            .dark-dropdown .Select-menu-outer {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E6EE !important;
                border-radius: 8px !important;
                margin-top: 4px;
                box-shadow: 0 8px 24px rgba(16,24,40,0.12) !important;
            }
            .dark-dropdown .Select-option {
                background-color: #FFFFFF !important;
                color: #1B2333 !important;
            }
            .dark-dropdown .Select-option.is-focused,
            .dark-dropdown .Select-option:hover {
                background-color: #EEF1FC !important;
                color: #1B2333 !important;
            }
            .dark-dropdown .Select-option.is-selected {
                background-color: #DCE3FA !important;
                color: #3B5FE0 !important;
            }
            .dark-dropdown .Select-arrow { border-color: #6B7280 transparent transparent !important; }
            .dark-dropdown.is-open .Select-arrow { border-color: transparent transparent #6B7280 !important; }
            .dark-dropdown .Select-clear-zone, .dark-dropdown .Select-arrow-zone {
                color: #6B7280 !important;
            }
            /* Multi-select tags */
            .dark-dropdown .Select-value {
                background-color: #EEF1FC !important;
                border: 1px solid #3B5FE0 !important;
                border-radius: 6px !important;
                color: #1B2333 !important;
            }
            .dark-dropdown .Select-value-icon {
                border-right: 1px solid #3B5FE0 !important;
                color: #6B7280 !important;
            }
            .dark-dropdown .Select-value-icon:hover {
                background-color: #DC2626 !important;
                color: #fff !important;
            }
            .dark-dropdown .Select-noresults { color: #6B7280 !important; background:#FFFFFF !important; }
            /* Fallback: also catch any react-select v2 hashed classnames just in case */
            .dark-dropdown div[class*="-control"] { background-color: #FFFFFF !important; border-color: #E2E6EE !important; }
            .dark-dropdown div[class*="-menu"] { background-color: #FFFFFF !important; }
            .dark-dropdown div[class*="-option"] { background-color: #FFFFFF !important; color: #1B2333 !important; }
            .dark-dropdown div[class*="-singleValue"],
            .dark-dropdown div[class*="-placeholder"],
            .dark-dropdown div[class*="-multiValue"] span,
            .dark-dropdown input { color: #1B2333 !important; }

            /* Tabs hover */
            .tab:hover { filter: brightness(0.97); transition: filter 0.15s ease; }

            /* Upload box hover */
            #upload-data:hover { border-color: #16A34A !important; background: #EAF7EF !important; }
            #upload-data { transition: all 0.2s ease; }

            /* Cards subtle elevation */
            .quality-card {
                box-shadow: 0 1px 3px rgba(16,24,40,0.06), 0 1px 2px rgba(16,24,40,0.04);
                transition: box-shadow 0.2s ease;
            }

            /* DataTable polish */
            .dash-spreadsheet-container .dash-spreadsheet-inner table {
                border-radius: 8px;
                overflow: hidden;
            }
            input::placeholder { color: #9AA3B5 !important; }

            /* Radio items focus ring */
            input[type="radio"] { accent-color: #16A34A; width: 16px; height: 16px; }
            .dark-radio label {
                color: #1B2333 !important;
                font-size: 13px !important;
            }
            .dark-radio label span { color: #1B2333 !important; }
            .dark-radio input[type="radio"] { margin-right: 8px; vertical-align: middle; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

def kpi(title, val, unit="", color=None):
    c = color or C["a2"]
    return html.Div([
        html.Div(style={"height":"3px","width":"32px","background":c,
                         "borderRadius":"3px","marginBottom":"10px"}),
        html.P(title, style={"color":C["muted"],"fontSize":"11px","margin":"0 0 6px 0",
                              "textTransform":"uppercase","letterSpacing":"1.2px","fontWeight":600}),
        html.H2(f"{val}{unit}", style={"color":c,"margin":0,"fontSize":"28px","fontWeight":800,
                                        "fontFamily":"'JetBrains Mono', monospace","letterSpacing":"-0.5px"}),
    ], className="quality-card", style=KPI)

def detail_table(tid, col_id):
    return html.Div(id=f"{tid}-panel", style={**CARD,"display":"none"}, children=[
        html.H3(id=f"{tid}-title", style={"margin":"0 0 12px 0","fontSize":"15px","color":C["a2"]}),
        dash_table.DataTable(
            id=f"{tid}-table",
            style_table={"overflowX":"auto"},
            style_cell={"background":C["card"],"color":C["text"],
                        "border":f"1px solid {C['border']}","fontSize":"12px","padding":"6px 10px"},
            style_header={"background":C["border"],"fontWeight":700,"color":C["text"]},
            style_data_conditional=[
                {"if":{"filter_query":f"{{{col_id}}} < 1.33"},"color":C["a3"]},
                {"if":{"filter_query":f"{{{col_id}}} >= 1.33"},"color":C["a2"]},
            ],
            page_size=10, sort_action="native",
        ),
    ])

# ── LAYOUT ────────────────────────────────────────────────────────────────────
app.layout = html.Div(
    style={"background":C["bg"],"minHeight":"100vh","fontFamily":"'Inter', sans-serif",
           "color":C["text"],"padding":"24px"},
    children=[

    # ── HEADER (dark strip, stays dark even on light theme) ──────────────────
    html.Div([
        html.Div(style={
            "width":"4px","background":f"linear-gradient(180deg, {C['a1']}, #5B7FFF)",
            "borderRadius":"4px","marginRight":"16px","flexShrink":0,
        }),
        html.Div([
            html.Div([
                html.Span("⚙️", style={"fontSize":"24px","marginRight":"10px"}),
                html.H1("Manufacturing Quality Dashboard",
                        style={"margin":0,"fontSize":"21px","fontWeight":800,
                               "letterSpacing":"-0.3px","display":"inline","verticalAlign":"middle",
                               "color":C["hdr_text"]}),
            ]),
            html.P("PC Business Group  ·  Process Capability Analytics  ·  Upload any month's Excel file to begin",
                   style={"color":C["hdr_muted"],"margin":"6px 0 0 0","fontSize":"12.5px",
                          "letterSpacing":"0.2px"}),
        ], style={"flex":1}),
        html.Div("v1.9 · margin fix", style={
            "fontFamily":"'JetBrains Mono', monospace","fontSize":"11px",
            "color":C["hdr_muted"],"background":"rgba(255,255,255,0.06)","padding":"4px 10px",
            "borderRadius":"6px","border":f"1px solid {C['hdr_border']}","alignSelf":"flex-start",
        }),
    ], className="quality-card", style={
        "background":C["hdr_bg"],"border":f"1px solid {C['hdr_border']}",
        "borderRadius":"12px","padding":"20px","marginBottom":"16px",
        "boxShadow":"0 1px 3px rgba(16,24,40,0.06), 0 1px 2px rgba(16,24,40,0.04)",
        "display":"flex","alignItems":"center"}),

    # ── FILE UPLOAD ───────────────────────────────────────────────────────────
    html.Div([
        dcc.Upload(
            id="upload-data",
            children=html.Div([
                html.Span("📂 ", style={"fontSize":"24px"}),
                html.Span(" Drag & Drop or "),
                html.A("Browse Excel File", style={"color":C["a1"],"cursor":"pointer",
                                                    "textDecoration":"underline"}),
                html.Br(),
                html.Span("Supports .xlsx files with Batch + Process sheets",
                          style={"fontSize":"12px","color":C["muted"]}),
            ], style={"textAlign":"center","padding":"8px"}),
            style={
                "width":"100%","padding":"20px","textAlign":"center",
                "background":C["upload"],"border":f"2px dashed {C['a1']}",
                "borderRadius":"12px","cursor":"pointer","color":C["text"],
            },
            multiple=False,
        ),
        html.Div([
            html.P("🧹 Cleaning Mode", style={"margin":"0 0 8px 0","fontSize":"13px",
                                               "fontWeight":700,"color":C["a2"]}),
            dcc.RadioItems(
                id="clean-toggle",
                className="dark-radio",
                options=[
                    {"label":"  Auto-clean this file (recommended for raw/uncleaned data)","value":"clean"},
                    {"label":"  Skip cleaning — file is already cleaned","value":"raw"},
                ],
                value="clean",
                inline=False,
                labelStyle={"display":"block","marginBottom":"6px","cursor":"pointer"},
            ),
        ], style={
            "marginTop":"14px","padding":"14px 16px",
            "background":C["upload"],
            "border":f"2px solid {C['a2']}",
            "borderRadius":"10px",
            "boxShadow":f"0 0 0 1px {C['a2']}33",
        }),
        html.Div(id="upload-status",
                 style={"marginTop":"10px","fontSize":"13px","textAlign":"center"}),
        html.Div(id="cleaning-summary", style={"marginTop":"12px"}),
    ], style={**CARD,"marginBottom":"16px"}),

    # ── FILTERS ───────────────────────────────────────────────────────────────
    html.Div([
        html.Label("Factory:", style={"color":C["muted"],"fontSize":"13px","marginRight":"8px",
                                       "fontWeight":600}),
        dcc.Dropdown(id="factory-filter", options=[], value=["All"], clearable=False,
                     multi=True, placeholder="Upload file first", className="dark-dropdown",
                     style={"width":"320px","marginRight":"24px"}),
        html.Label("Week:", style={"color":C["muted"],"fontSize":"13px","marginRight":"8px",
                                    "fontWeight":600}),
        dcc.Dropdown(id="week-filter", options=[], value=["All"], clearable=False,
                     multi=True, placeholder="Upload file first", className="dark-dropdown",
                     style={"width":"380px"}),
    ], style={"display":"flex","alignItems":"center","marginBottom":"16px",
              "flexWrap":"wrap","gap":"8px"}),

    # ── DYNAMIC KPIs ──────────────────────────────────────────────────────────
    html.Div(id="kpi-row",
             style={"display":"flex","gap":"12px","flexWrap":"wrap","marginBottom":"20px"}),

    # ── TABS ──────────────────────────────────────────────────────────────────
    dcc.Tabs(id="tabs", value="batch", style=TABS_CONT, children=[

        dcc.Tab(label="📦  Batch Analysis", value="batch",
                style=TAB_STYLE, selected_style=TAB_SELECTED,
                children=[html.Div(style={"marginTop":"16px"}, children=[
                    html.Div([
                        html.Div(dcc.Graph(id="b-batches"),    style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="b-over-under"), style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div([
                        html.Div(dcc.Graph(id="b-dosing"),  style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="b-pp-ppk"),  style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div(dcc.Graph(id="b-cpk-bar"), style=CARD),
                    detail_table("b-detail","Avg Cpk"),

                    html.Div([
                        html.H3("✅❌ Pass / Fail Summary — Cp, Cpk, Pp, Ppk by Factory & Parameter",
                                style={"margin":"0 0 8px 0","fontSize":"15px","color":C["a2"]}),
                        html.P("Shows, for each Factory + Parameter combination, how many batches "
                               "achieved (≥1.33) vs failed (<1.33) for each metric. "
                               "E.g. Pondicherry · Noodles: 12 total batches → Cpk Pass: 5, Cpk Fail: 7.",
                               style={"margin":"0 0 12px 0","color":C["muted"],"fontSize":"12px"}),
                        dash_table.DataTable(
                            id="b-summary-table", columns=[],
                            style_table={"overflowX":"auto"},
                            style_cell={"background":C["card"],"color":C["text"],
                                        "border":f"1px solid {C['border']}",
                                        "fontSize":"12px","padding":"6px 10px","textAlign":"center"},
                            style_header={"background":C["border"],"fontWeight":700,"color":C["text"]},
                            style_cell_conditional=[
                                {"if":{"column_id":"Factory"},"textAlign":"left","fontWeight":600},
                                {"if":{"column_id":"Parameter"},"textAlign":"left"},
                            ],
                            style_data_conditional=[
                                {"if":{"column_id":c}, "color":C["a2"]}
                                for c in ["Cp Pass","Cpk Pass","Pp Pass","Ppk Pass"]
                            ] + [
                                {"if":{"column_id":c}, "color":C["a3"]}
                                for c in ["Cp Fail","Cpk Fail","Pp Fail","Ppk Fail"]
                            ],
                            page_size=15, sort_action="native", filter_action="native",
                        ),
                    ], style=CARD),

                    html.Div(dcc.Graph(id="b-heatmap"), style=CARD),
                    html.Div([
                        html.H3("📋 Raw Batch Data",
                                style={"margin":"0 0 12px 0","fontSize":"15px"}),
                        dash_table.DataTable(
                            id="b-raw-table", columns=[],
                            style_table={"overflowX":"auto"},
                            style_cell={"background":C["card"],"color":C["text"],
                                        "border":f"1px solid {C['border']}",
                                        "fontSize":"12px","padding":"6px 10px"},
                            style_header={"background":C["border"],"fontWeight":700,"color":C["text"]},
                            style_data_conditional=[
                                {"if":{"filter_query":"{Avg Cpk} < 1.33"},"color":C["a3"]},
                                {"if":{"filter_query":"{Avg Cpk} >= 1.33"},"color":C["a2"]},
                            ],
                            page_size=15, sort_action="native", filter_action="native",
                        ),
                    ], style=CARD),
                ])]),

        dcc.Tab(label="⚙️  Process / Realtime Cpk", value="process",
                style=TAB_STYLE, selected_style=TAB_SELECTED,
                children=[html.Div(style={"marginTop":"16px"}, children=[
                    html.Div([
                        html.Div(dcc.Graph(id="p-cpk-trend"), style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="p-pp-trend"),  style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div(dcc.Graph(id="p-cpk-bar"), style=CARD),
                    detail_table("p-detail","Avg_Cpk"),
                    html.Div(dcc.Graph(id="p-heatmap"), style=CARD),
                    html.Div([
                        html.H3("📋 Raw Process Data",
                                style={"margin":"0 0 12px 0","fontSize":"15px"}),
                        dash_table.DataTable(
                            id="p-raw-table", columns=[],
                            style_table={"overflowX":"auto"},
                            style_cell={"background":C["card"],"color":C["text"],
                                        "border":f"1px solid {C['border']}",
                                        "fontSize":"12px","padding":"6px 10px"},
                            style_header={"background":C["border"],"fontWeight":700,"color":C["text"]},
                            style_data_conditional=[
                                {"if":{"filter_query":"{Avg_Cpk} < 1.33"},"color":C["a3"]},
                                {"if":{"filter_query":"{Avg_Cpk} >= 1.33"},"color":C["a2"]},
                            ],
                            page_size=15, sort_action="native", filter_action="native",
                        ),
                    ], style=CARD),
                ])]),

        dcc.Tab(label="🔬  EDA & Insights", value="eda",
                style=TAB_STYLE, selected_style=TAB_SELECTED,
                children=[html.Div(style={"marginTop":"16px"}, children=[
                    html.Div([
                        html.H3("📖 What is EDA?",
                                style={"margin":"0 0 8px 0","fontSize":"15px","color":C["a2"]}),
                        html.P("Exploratory Data Analysis — understand your data before building any model. "
                               "All charts respond to the Factory & Week filters above.",
                               style={"margin":0,"color":C["muted"],"fontSize":"13px","lineHeight":"1.6"}),
                    ], style={**CARD,"background":"#EAF7EF","border":f"1px solid {C['a2']}"}),
                    html.Div([
                        html.Div(dcc.Graph(id="e-pie"),     style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="e-missing"), style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div([
                        html.P("💡 +1 (blue) = strong positive. –1 (red) = opposite. 0 = no relationship.",
                               style={"color":C["muted"],"fontSize":"12px","margin":"0 0 8px 0"}),
                        dcc.Graph(id="e-corr"),
                    ], style=CARD),
                    html.Div([
                        html.Div(dcc.Graph(id="e-dist"),          style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="e-pass-fail-bar"), style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div([
                        html.Div([
                            html.P("💡 Box = middle 50%. Line = median. Dots = outliers.",
                                   style={"color":C["muted"],"fontSize":"12px","margin":"0 0 8px 0"}),
                            dcc.Graph(id="e-box-factory"),
                        ], style={**CARD,"flex":1}),
                        html.Div([
                            html.P("💡 Wide box = inconsistent process for that ingredient.",
                                   style={"color":C["muted"],"fontSize":"12px","margin":"0 0 8px 0"}),
                            dcc.Graph(id="e-box-param"),
                        ], style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                    html.Div([
                        html.Div([
                            html.P("💡 Points trending upward = better dosing → better Cpk.",
                                   style={"color":C["muted"],"fontSize":"12px","margin":"0 0 8px 0"}),
                            dcc.Graph(id="e-dosing-cpk"),
                        ], style={**CARD,"flex":1}),
                        html.Div([
                            html.P("💡 On the green diagonal = centred process. Top-right = world class.",
                                   style={"color":C["muted"],"fontSize":"12px","margin":"0 0 8px 0"}),
                            dcc.Graph(id="e-cp-cpk"),
                        ], style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),
                ])]),

        dcc.Tab(label="🤖  Root Cause Analysis", value="rootcause",
                style=TAB_STYLE, selected_style=TAB_SELECTED,
                children=[html.Div(style={"marginTop":"16px"}, children=[

                    html.Div([
                        html.H3("🤖 What is Root Cause Analysis?",
                                style={"margin":"0 0 8px 0","fontSize":"15px","color":C["a1"]}),
                        html.P([
                            "A ",html.Strong("Random Forest")," model is trained on your batch data to predict "
                            "whether a batch will pass or fail Cpk (≥1.33). It then ranks which factors "
                            "(Factory, Parameter, Week, Dosing Accuracy etc.) are most responsible — "
                            "just like Vegam did for HUL’s Golden Batch project. ",
                            html.Strong("Higher % = stronger driver of Cpk pass/fail.")
                        ], style={"margin":0,"color":C["muted"],"fontSize":"13px","lineHeight":"1.7"}),
                    ], style={**CARD,"background":"#EEF1FC","border":f"1px solid {C['a1']}"}),

                    html.Div([dcc.Graph(id="rf-importance")], style=CARD),

                    html.Div([
                        html.Div([
                            html.H3("💡 Plain-English Root Cause Summary",
                                    style={"margin":"0 0 12px 0","fontSize":"15px","color":C["a2"]}),
                            html.Div(id="rf-insight-text",
                                     style={"fontSize":"13px","lineHeight":"1.9","color":C["text"]}),
                        ], style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="rf-factory-bar"), style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),

                    html.Div([
                        html.P([html.Strong("Model: "),"Random Forest (100 trees, max depth 5) · ",
                                html.Strong("Target: "),"Cpk ≥ 1.33 = Pass, Cpk < 1.33 = Fail · ",
                                html.Strong("Note: "),"Model trains on all batch data; bar chart & insights reflect your filter selection."],
                               style={"margin":0,"color":C["muted"],"fontSize":"11px","lineHeight":"1.8"}),
                    ], style={**CARD,"background":C["upload"],"border":f"1px solid {C['border']}",
                              "padding":"12px 16px"}),

                ])]),

        dcc.Tab(label="🥇  Golden Batch Finder", value="golden",
                style=TAB_STYLE, selected_style=TAB_SELECTED,
                children=[html.Div(style={"marginTop":"16px"}, children=[

                    html.Div([
                        html.H3("🥇 What is the Golden Batch Finder?",
                                style={"margin":"0 0 8px 0","fontSize":"15px","color":"#D97706"}),
                        html.P(
                            "Automatically identifies your top-performing batches (by Cpk) and extracts "
                            "the exact conditions that made them succeed — so every factory can replicate "
                            "those settings. This is the same approach Vegam used for HUL’s Golden Batch project.",
                            style={"margin":0,"color":C["muted"],"fontSize":"13px","lineHeight":"1.7"}),
                    ], style={**CARD,"background":"#FFFBEB","border":f"1px solid {C['a4']}"}),

                    # Threshold slider
                    html.Div([
                        html.Label("🎯 Top % of batches to define as Golden:",
                                   style={"fontWeight":600,"fontSize":"14px","color":C["text"],
                                          "marginBottom":"12px","display":"block"}),
                        dcc.Slider(id="golden-threshold", min=5, max=30, step=5, value=15,
                                   marks={5:"Top 5%",10:"Top 10%",15:"Top 15%",
                                          20:"Top 20%",25:"Top 25%",30:"Top 30%"},
                                   tooltip={"placement":"bottom","always_visible":False}),
                        html.Div(id="golden-count-label",
                                 style={"marginTop":"10px","fontSize":"13px","color":C["muted"]}),
                    ], style={**CARD,"paddingBottom":"28px"}),

                    # Golden range summary cards
                    html.Div(id="golden-range-cards",
                             style={"display":"flex","gap":"12px","flexWrap":"wrap","marginBottom":"16px"}),

                    # Side by side: golden vs failing comparison chart + factory breakdown
                    html.Div([
                        html.Div(dcc.Graph(id="golden-compare-chart"), style={**CARD,"flex":1}),
                        html.Div(dcc.Graph(id="golden-factory-chart"), style={**CARD,"flex":1}),
                    ], style={"display":"flex","gap":"16px"}),

                    # Golden batches table
                    html.Div([
                        html.H3(id="golden-table-title",
                                style={"margin":"0 0 8px 0","fontSize":"15px","color":"#D97706"}),
                        html.P("These are your benchmark batches. Study their conditions and replicate them.",
                               style={"margin":"0 0 12px 0","color":C["muted"],"fontSize":"12px"}),
                        dash_table.DataTable(
                            id="golden-table", columns=[],
                            style_table={"overflowX":"auto"},
                            style_cell={"background":C["card"],"color":C["text"],
                                        "border":f"1px solid {C['border']}",
                                        "fontSize":"12px","padding":"6px 10px"},
                            style_header={"background":"#FEF3C7","fontWeight":700,"color":"#92400E"},
                            style_data_conditional=[
                                {"if":{"filter_query":"{Avg Cpk} >= 1.33"},"color":C["a2"],"fontWeight":600},
                            ],
                            page_size=15, sort_action="native",
                        ),
                    ], style=CARD),

                ])]),
    ],),

    # hidden store for parsed data
    dcc.Store(id="store-batch"),
    dcc.Store(id="store-proc"),
    dcc.Store(id="store-weeks"),
    dcc.Store(id="store-golden-pct", data=15),

    html.P("Upload your Excel file to begin · PC BG Quality Dashboard",
           style={"color":C["muted"],"fontSize":"11px","textAlign":"center","marginTop":"8px"}),
])

# ── CALLBACK 0 — Smart "All" handling for multi-select dropdowns ─────────────

@app.callback(
    Output("factory-filter","value"),
    Input("factory-filter","value"),
    prevent_initial_call=True,
)
def clean_factory_selection(values):
    if not values:
        return ["All"]
    if "All" in values and len(values) > 1:
        return [v for v in values if v != "All"]
    return values

@app.callback(
    Output("week-filter","value"),
    Input("week-filter","value"),
    prevent_initial_call=True,
)
def clean_week_selection(values):
    if not values:
        return ["All"]
    if "All" in values and len(values) > 1:
        return [v for v in values if v != "All"]
    return values

# ── CALLBACK 1 — Parse uploaded file & store ──────────────────────────────────

@app.callback(
    Output("store-batch",     "data"),
    Output("store-proc",      "data"),
    Output("store-weeks",     "data"),
    Output("upload-status",   "children"),
    Output("cleaning-summary","children"),
    Output("factory-filter",  "options"),
    Output("factory-filter",  "value"),
    Output("week-filter",     "options"),
    Output("week-filter",     "value"),
    Input("upload-data",      "contents"),
    Input("clean-toggle",     "value"),
    State("upload-data",      "filename"),
    prevent_initial_call=True,
)
def handle_upload(contents, clean_mode, filename):
    if contents is None:
        return None, None, None, "", None, [], ["All"], [], ["All"]

    df_batch, df_proc, err = parse_upload(contents, filename)
    if err:
        status = html.Span(err, style={"color":C["a3"]})
        return None, None, None, status, None, [], ["All"], [], ["All"]

    # Step 1 — basic prep (junk rows, numeric conversion, week detection)
    batch_raw, weeks = prep_batch(df_batch)
    proc_raw          = prep_proc(df_proc, weeks)

    if clean_mode == "clean":
        # Step 2 — auto-clean (duplicates, missing, outliers — same rules as clean_data.py)
        batch, b_stats = clean_batch_data(batch_raw)
        proc,  p_stats = clean_proc_data(proc_raw)
    else:
        batch, proc = batch_raw, proc_raw
        b_stats = {"initial": len(batch), "final": len(batch),
                   "missing_removed":0,"duplicates_removed":0,
                   "cpk_outliers_removed":0,"dosing_outliers_removed":0}
        p_stats = {"initial": len(proc), "final": len(proc),
                   "missing_removed":0,"duplicates_removed":0,"cpk_outliers_removed":0}

    # Re-detect weeks in case any week got fully removed during cleaning
    weeks = [w for w in weeks if w in batch["Week"].dropna().unique().tolist()
             or w in proc["Week"].dropna().unique().tolist()]
    batch["Week"] = pd.Categorical(batch["Week"], categories=weeks, ordered=True)
    proc["Week"]  = pd.Categorical(proc["Week"],  categories=weeks, ordered=True)

    factories = ["All"] + sorted(batch["Factory"].dropna().unique().tolist())
    week_opts = [{"label":"All Weeks","value":"All"}] + \
                [{"label":f"Week {i+1}  ({w})","value":w} for i, w in enumerate(weeks)]
    fact_opts = [{"label":f,"value":f} for f in factories]

    status = html.Span(
        f"✅ Loaded: {filename}  |  {len(batch)} batch rows  |  {len(proc)} process rows  |  {len(weeks)} weeks detected",
        style={"color":C["a2"]})

    def stat_row(label, before, after, removed_breakdown):
        return html.Div([
            html.Div([
                html.Span(label, style={"fontWeight":600,"color":C["text"]}),
                html.Span(f"  {before} → {after} rows", style={"color":C["a2"],"marginLeft":"8px"}),
            ]),
            html.Div(removed_breakdown,
                     style={"color":C["muted"],"fontSize":"12px","marginTop":"2px"}),
        ], style={"flex":1})

    if clean_mode == "clean":
        b_removed = (f"Removed: {b_stats['missing_removed']} missing-data rows · "
                     f"{b_stats['duplicates_removed']} duplicates · "
                     f"{b_stats['cpk_outliers_removed']} Cpk outliers · "
                     f"{b_stats['dosing_outliers_removed']} dosing-accuracy outliers")
        p_removed = (f"Removed: {p_stats['missing_removed']} missing-data rows · "
                     f"{p_stats['duplicates_removed']} duplicates · "
                     f"{p_stats['cpk_outliers_removed']} Cpk outliers")
        summary = html.Div([
            html.H3("🧹 Auto-Cleaning Summary",
                    style={"margin":"0 0 10px 0","fontSize":"14px","color":C["a2"]}),
            html.Div([
                stat_row("Batch sheet:",   b_stats["initial"], b_stats["final"], b_removed),
                stat_row("Process sheet:", p_stats["initial"], p_stats["final"], p_removed),
            ], style={"display":"flex","gap":"24px","flexWrap":"wrap"}),
            html.P("Outliers are detected automatically using the IQR method (3×IQR), "
                   "recalculated fresh for this file.",
                   style={"color":C["muted"],"fontSize":"11px","margin":"10px 0 0 0"}),
        ], style={**CARD,"background":"#EAF7EF","border":f"1px solid {C['a2']}","marginBottom":0})
    else:
        summary = html.Div([
            html.H3("ℹ️ Cleaning Skipped",
                    style={"margin":"0 0 6px 0","fontSize":"14px","color":C["a4"]}),
            html.P(f"Using file as-is: {b_stats['final']} batch rows, {p_stats['final']} process rows. "
                   "No duplicate/outlier/missing-data filtering applied.",
                   style={"color":C["muted"],"fontSize":"12px","margin":0}),
        ], style={**CARD,"background":"#2a2210","border":f"1px solid {C['a4']}","marginBottom":0})

    return (batch.to_json(date_format="iso", orient="split"),
            proc.to_json(date_format="iso",  orient="split"),
            weeks, status, summary, fact_opts, ["All"], week_opts, ["All"])

# ── CALLBACK 2 — KPIs ─────────────────────────────────────────────────────────

@app.callback(
    Output("kpi-row","children"),
    Input("store-batch","data"),
    Input("factory-filter","value"),
    Input("week-filter","value"),
)
def update_kpis(batch_json, f, w):
    if not batch_json:
        return [html.P("⬆️ Upload an Excel file to see KPIs",
                       style={"color":C["muted"],"margin":"10px 0"})]
    batch = pd.read_json(io.StringIO(batch_json), orient="split")
    if "Week" in batch.columns: batch["Week"] = batch["Week"].astype(str)
    d = filter_data(batch, f, w)
    total    = len(d)
    passing  = int((d["Avg Cpk"]  >= 1.33).sum()) if "Avg Cpk"  in d.columns else 0
    failing  = total - passing
    pass_pct = round(passing / total * 100, 1) if total > 0 else 0
    pp_total = d["Avg Pp"].dropna().__len__() if "Avg Pp" in d.columns else 0
    pp_pass  = int((d["Avg Pp"].dropna()  >= 1.33).sum()) if pp_total > 0 else 0
    ppk_pass = int((d["Avg Ppk"].dropna() >= 1.33).sum()) if pp_total > 0 else 0
    pp_pct   = round(pp_pass  / pp_total * 100, 1) if pp_total > 0 else 0
    ppk_pct  = round(ppk_pass / pp_total * 100, 1) if pp_total > 0 else 0
    return [
        kpi("Total Batches",    total),
        kpi("Cpk Pass (≥1.33)", passing, "",   C["a2"]),
        kpi("Cpk Fail (<1.33)", failing, "",   C["a3"]),
        kpi("Cpk Pass Rate",    f"{pass_pct}", "%", C["a2"] if pass_pct>=50 else C["a3"]),
        kpi("Pp ≥ 1.33",        f"{pp_pct}",  "%", C["a2"] if pp_pct>=50  else C["a4"]),
        kpi("Ppk ≥ 1.33",       f"{ppk_pct}", "%", C["a2"] if ppk_pct>=50 else C["a4"]),
    ]

# ── CALLBACK 3 — Batch Tab ────────────────────────────────────────────────────

@app.callback(
    Output("b-batches","figure"),  Output("b-over-under","figure"),
    Output("b-dosing","figure"),   Output("b-pp-ppk","figure"),
    Output("b-cpk-bar","figure"),  Output("b-heatmap","figure"),
    Output("b-raw-table","data"),  Output("b-raw-table","columns"),
    Output("b-summary-table","data"), Output("b-summary-table","columns"),
    Input("store-batch","data"),
    Input("factory-filter","value"), Input("week-filter","value"),
)
def update_batch(batch_json, f, w):
    empty_cols = [{"name":c,"id":c} for c in BATCH_COLS]
    if not batch_json:
        return (EMPTY_FIG,EMPTY_FIG,EMPTY_FIG,EMPTY_FIG,
                EMPTY_FIG,EMPTY_FIG,[], empty_cols, [], [])
    batch = pd.read_json(io.StringIO(batch_json), orient="split")
    if "Week" in batch.columns: batch["Week"] = batch["Week"].astype(str)
    d = filter_data(batch, f, w)
    avail = [c for c in BATCH_COLS if c in d.columns]
    rows  = d[avail].dropna(subset=["Date Range"]).to_dict("records")
    cols  = [{"name":c,"id":c} for c in avail]
    summary_rows, summary_cols = build_pass_fail_summary(batch, f, w)
    return (fig_batches_per_week(batch,f,w), fig_over_under(batch,f,w),
            fig_dosing_accuracy(batch,f,w), fig_factory_pp_ppk(batch,f,w),
            fig_batch_cpk_bar(batch,f,w),   fig_batch_heatmap(batch,f,w),
            rows, cols, summary_rows, summary_cols)

@app.callback(
    Output("b-detail-panel","style"), Output("b-detail-title","children"),
    Output("b-detail-table","columns"), Output("b-detail-table","data"),
    Input("b-cpk-bar","clickData"),
    Input("store-batch","data"),
    Input("factory-filter","value"), Input("week-filter","value"),
)
def batch_detail(click_data, batch_json, f, w):
    hidden = {**CARD,"display":"none"}
    if not click_data or not batch_json:
        return hidden,"",[], []
    batch = pd.read_json(io.StringIO(batch_json), orient="split")
    if "Week" in batch.columns: batch["Week"] = batch["Week"].astype(str)
    pt  = click_data["points"][0]
    sf  = pt["customdata"][0]
    sp  = pt["customdata"][1]
    col = "Universal_Parameter'26"
    d   = filter_data(batch, f, w)
    d   = d[(d["Factory"]==sf) & (d[col]==sp)] if col in d.columns else d[d["Factory"]==sf]
    if d.empty: return hidden,"",[], []
    avg    = d["Avg Cpk"].mean()
    status = "✅ PASS" if avg>=1.33 else "❌ FAIL"
    title  = f"🔍 {sf} · {sp}  |  Avg Cpk: {avg:.2f}  {status}"
    avail  = [c for c in BATCH_COLS if c in d.columns]
    return ({**CARD,"display":"block"}, title,
            [{"name":c,"id":c} for c in avail],
            d[avail].dropna(subset=["Date Range"]).to_dict("records"))

# ── CALLBACK 4 — Process Tab ──────────────────────────────────────────────────

@app.callback(
    Output("p-cpk-trend","figure"), Output("p-pp-trend","figure"),
    Output("p-cpk-bar","figure"),   Output("p-heatmap","figure"),
    Output("p-raw-table","data"),   Output("p-raw-table","columns"),
    Input("store-proc","data"),
    Input("factory-filter","value"), Input("week-filter","value"),
)
def update_process(proc_json, f, w):
    empty_cols = [{"name":c,"id":c} for c in PROC_COLS]
    if not proc_json:
        return (EMPTY_FIG,EMPTY_FIG,EMPTY_FIG,EMPTY_FIG,[], empty_cols)
    proc  = pd.read_json(io.StringIO(proc_json), orient="split")
    d     = filter_data(proc, f, w)
    avail = [c for c in PROC_COLS if c in d.columns]
    rows  = d[avail].dropna(subset=["Date Range"]).to_dict("records")
    cols  = [{"name":c,"id":c} for c in avail]
    return (fig_proc_cpk_trend(proc,f,w), fig_proc_pp_trend(proc,f,w),
            fig_proc_cpk_bar(proc,f,w),   fig_proc_heatmap(proc,f,w),
            rows, cols)

@app.callback(
    Output("p-detail-panel","style"), Output("p-detail-title","children"),
    Output("p-detail-table","columns"), Output("p-detail-table","data"),
    Input("p-cpk-bar","clickData"),
    Input("store-proc","data"),
    Input("factory-filter","value"), Input("week-filter","value"),
)
def process_detail(click_data, proc_json, f, w):
    hidden = {**CARD,"display":"none"}
    if not click_data or not proc_json:
        return hidden,"",[], []
    proc = pd.read_json(io.StringIO(proc_json), orient="split")
    pt   = click_data["points"][0]
    sf, sp = pt["customdata"][0], pt["customdata"][1]
    d = filter_data(proc, f, w)
    d = d[(d["Factory"]==sf) & (d["Parameter"]==sp)]
    if d.empty: return hidden,"",[], []
    avg    = d["Avg_Cpk"].mean()
    status = "✅ PASS" if avg>=1.33 else "❌ FAIL"
    title  = f"🔍 {sf} · {sp}  |  Avg Cpk: {avg:.2f}  {status}"
    avail  = [c for c in PROC_COLS if c in d.columns]
    return ({**CARD,"display":"block"}, title,
            [{"name":c,"id":c} for c in avail],
            d[avail].dropna(subset=["Date Range"]).to_dict("records"))

# ── CALLBACK 5 — EDA Tab ──────────────────────────────────────────────────────

@app.callback(
    Output("e-pie","figure"),          Output("e-missing","figure"),
    Output("e-corr","figure"),         Output("e-dist","figure"),
    Output("e-pass-fail-bar","figure"),Output("e-box-factory","figure"),
    Output("e-box-param","figure"),    Output("e-dosing-cpk","figure"),
    Output("e-cp-cpk","figure"),
    Input("store-batch","data"),
    Input("factory-filter","value"), Input("week-filter","value"),
)
def update_eda(batch_json, f, w):
    if not batch_json:
        return tuple([EMPTY_FIG]*9)
    batch = pd.read_json(io.StringIO(batch_json), orient="split")
    if "Week" in batch.columns: batch["Week"] = batch["Week"].astype(str)
    return (fig_pass_fail_pie(batch,f,w),      fig_missing_values(batch,f,w),
            fig_corr_heatmap(batch,f,w),        fig_cpk_distribution(batch,f,w),
            fig_pass_fail_by_factory(batch,f,w),fig_boxplot_factory(batch,f,w),
            fig_boxplot_param(batch,f,w),        fig_dosing_vs_cpk(batch,f,w),
            fig_cp_vs_cpk(batch,f,w))

# ── CALLBACK 6 — Root Cause Tab ───────────────────────────────────────────────

@app.callback(
    Output("rf-importance",   "figure"),
    Output("rf-insight-text", "children"),
    Output("rf-factory-bar",  "figure"),
    Input("store-batch", "data"),
    Input("factory-filter", "value"),
    Input("week-filter",    "value"),
)
def update_rootcause(batch_json, f, w):
    empty_insight = html.P("Upload a file to see root cause insights.",
                            style={"color": C["muted"], "fontStyle": "italic"})
    if not batch_json:
        return EMPTY_FIG, empty_insight, EMPTY_FIG

    batch = pd.read_json(io.StringIO(batch_json), orient="split")
    if "Week" in batch.columns: batch["Week"] = batch["Week"].astype(str)

    # Feature importance chart (trains on filtered data so filters are meaningful)
    fig_imp, acc, n = fig_rf_importance(batch, f, w)

    # Factory pass rate bar (filtered)
    fig_fact = fig_rf_factory_pred(batch, f, w)

    # Insight text
    d = filter_data(batch, f, w)
    imp_df, _, _ = build_rf_model(d)
    insight_lines = generate_insight_text(imp_df, batch, f, w)

    if isinstance(insight_lines, str):
        # Error message
        insight_children = html.P(insight_lines, style={"color": C["muted"], "fontStyle": "italic"})
    else:
        insight_children = html.Div([
            html.P(line.replace("**", ""), style={
                "margin": "0 0 10px 0",
                "borderLeft": f"3px solid {C['a1']}",
                "paddingLeft": "12px",
            }) for line in insight_lines
        ])

    return fig_imp, insight_children, fig_fact


# ── CALLBACK 7 — Golden Batch Tab ─────────────────────────────────────────────

@app.callback(
    Output("golden-count-label",   "children"),
    Output("golden-range-cards",   "children"),
    Output("golden-compare-chart", "figure"),
    Output("golden-factory-chart", "figure"),
    Output("golden-table-title",   "children"),
    Output("golden-table",         "columns"),
    Output("golden-table",         "data"),
    Input("store-batch",       "data"),
    Input("factory-filter",    "value"),
    Input("week-filter",       "value"),
    Input("store-golden-pct",  "data"),
    Input("tabs",              "value"),
)
def update_golden(batch_json, f, w, pct, active_tab):
    empty = ("Upload a file to see Golden Batch analysis.",
             [], EMPTY_FIG, EMPTY_FIG, "🥇 Golden Batches", [], [])
    if not batch_json:
        return empty

    try:
        batch = pd.read_json(io.StringIO(batch_json), orient="split")
        if "Week" in batch.columns:
            batch["Week"] = batch["Week"].astype(str)
        pct = pct or 15

        golden, failing, thresh = get_golden_batches(batch, f, w, pct)

        if golden.empty:
            return ("No data for selected filters — try All Weeks / All Factories.",
                    [], EMPTY_FIG, EMPTY_FIG, "🥇 Golden Batches", [], [])

        total_filtered = len(filter_data(batch, f, w).dropna(subset=["Avg Cpk"]))
        count_label = (f"Showing top {pct}% of batches by Avg Cpk — "
                       f"{len(golden)} golden batches out of {total_filtered} total "
                       f"(Cpk ≥ {thresh})")

        # Range summary cards
        cards = []
        for label, col, unit, color in [
            ("Avg Cpk Range",         "Avg Cpk",          "",   "#D97706"),
            ("Avg Cp Range",          "Avg Cp",            "",   C["a1"]),
            ("Dosing Accuracy Range", "Dosing Accuracy %", "%",  C["a2"]),
        ]:
            if col in golden.columns:
                cards.append(golden_range_card(
                    label,
                    golden[col],
                    failing[col] if col in failing.columns else pd.Series(),
                    unit, color
                ))

        if "Factory" in golden.columns:
            top_factory = golden["Factory"].value_counts().index[0]
            top_count   = golden["Factory"].value_counts().iloc[0]
            cards.append(html.Div([
                html.Div(style={"height":"3px","background":C["a2"],
                                "borderRadius":"3px","marginBottom":"10px"}),
                html.P("Top Golden Factory", style={"color":C["muted"],"fontSize":"11px",
                        "margin":"0 0 4px 0","textTransform":"uppercase",
                        "letterSpacing":"1px","fontWeight":600}),
                html.H3(top_factory, style={"color":C["a2"],"margin":"0 0 4px 0",
                        "fontSize":"18px","fontWeight":800}),
                html.P(f"{top_count} golden batches",
                       style={"color":C["muted"],"fontSize":"11px","margin":0}),
            ], style={**KPI, "borderLeft":f"3px solid {C['a2']}"}))

        col_p = "Universal_Parameter'26"
        if col_p in golden.columns:
            top_param = golden[col_p].value_counts().index[0]
            top_p_cnt = golden[col_p].value_counts().iloc[0]
            cards.append(html.Div([
                html.Div(style={"height":"3px","background":C["a1"],
                                "borderRadius":"3px","marginBottom":"10px"}),
                html.P("Top Golden Parameter", style={"color":C["muted"],"fontSize":"11px",
                        "margin":"0 0 4px 0","textTransform":"uppercase",
                        "letterSpacing":"1px","fontWeight":600}),
                html.H3(top_param, style={"color":C["a1"],"margin":"0 0 4px 0",
                        "fontSize":"18px","fontWeight":800}),
                html.P(f"{top_p_cnt} golden batches",
                       style={"color":C["muted"],"fontSize":"11px","margin":0}),
            ], style={**KPI, "borderLeft":f"3px solid {C['a1']}"}))

        fig_compare = fig_golden_compare(golden, failing)
        fig_factory = fig_golden_factory(golden, batch, f, w)

        avail = [c for c in GOLDEN_COLS if c in golden.columns]
        golden_sorted = golden[avail].sort_values("Avg Cpk", ascending=False)
        table_title = f"🥇 Golden Batches — Top {pct}%  ({len(golden)} batches, Avg Cpk ≥ {thresh})"
        cols    = [{"name": c, "id": c} for c in avail]
        records = golden_sorted.round(3).to_dict("records")

        return (count_label, cards, fig_compare, fig_factory, table_title, cols, records)

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return (f"⚠️ Error: {str(e)}", [], EMPTY_FIG, EMPTY_FIG,
                "🥇 Golden Batches — Error (check terminal)", [], [])


# ── CALLBACK 8 — Sync slider → store (so golden callback always has a value) ──
@app.callback(
    Output("store-golden-pct", "data"),
    Input("golden-threshold",  "value"),
    prevent_initial_call=True,
)
def sync_golden_pct(val):
    return val or 15


# ── RUN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", PORT))
    debug = os.environ.get("DEBUG", "False") == "True"
    print(f"\n✅  Dashboard running → http://127.0.0.1:{port}\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
