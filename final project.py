
# msy_dashboard_app_pro_live_v5_3.py
# Run: streamlit run msy_dashboard_app_pro_live_v5_3.py

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple, Dict, Set

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


def _safe_number_format(df: pd.DataFrame, default_int="{:,.0f}", default_float="{:,.2f}", extra: dict | None = None):
    # Build a format dict only for numeric columns to avoid formatting errors
    fmt = {}
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    for c in num_cols:
        name = str(c).lower()
        s = pd.to_numeric(df[c], errors="coerce")
        if any(k in name for k in ["avg","std","rate","cost","price","forecast","observed"]) or (s.dropna() % 1 != 0).any():
            fmt[c] = default_float
        else:
            fmt[c] = default_int
    if extra:
        fmt.update(extra)
    return fmt

def _show_df(df: pd.DataFrame, extra_fmt: dict | None = None):
    try:
        st.dataframe(df.style.format(_safe_number_format(df, extra=extra_fmt)))
    except Exception as e:
        st.warning(f"Formatting fallback due to: {e}")
        st.dataframe(df)
st.set_page_config(page_title="MSY — Inventory Intelligence", layout="wide")
st.title("Mai Shan Yun — Inventory Intelligence")

# ---------- Utilities ----------

def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).strip().lower())

def canonicalize(x: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(x).strip().lower())

def tokens(x: str) -> Set[str]:
    return set(re.findall(r'[a-z0-9]+', str(x).lower()))

STOPWORDS = {
    "ramen","rice","noodle","noodles","soup","tossed","fried","bowl","combo","w","w/","with",
    "lg","sm","large","small","regular","reg","spicy","mild","hot","cold","dry"
}

def _tokenize_clean(x: str) -> set[str]:
    t = [w for w in re.findall(r'[a-z0-9]+', str(x).lower()) if w not in STOPWORDS]
    return set(t)

def best_token_overlap_match(key: str, candidates: Dict[str, str]) -> Optional[str]:
    toks_key = _tokenize_clean(key) or tokens(key)
    best_score = 0.0
    best_k = None
    for k in candidates.keys():
        toks_k = _tokenize_clean(k) or tokens(k)
        if not toks_key or not toks_k:
            continue
        if toks_k.issubset(toks_key) or toks_key.issubset(toks_k):
            score = 1.0
        else:
            inter = len(toks_key & toks_k)
            union = len(toks_key | toks_k)
            if union == 0:
                continue
            score = inter / union
        if score > best_score:
            best_score, best_k = score, k
    if best_k is None:
        ck = canonicalize(key)
        for k in candidates.keys():
            rk = canonicalize(k)
            if ck in rk or rk in ck:
                return k
    return best_k if best_score >= 0.30 else None

@st.cache_data
def read_csv_any(path_or_buf) -> pd.DataFrame:
    try:
        return pd.read_csv(path_or_buf)
    except Exception:
        return pd.read_csv(path_or_buf, encoding="latin-1")

def preview(df: pd.DataFrame, title: str) -> None:
    st.caption(title)
    st.dataframe(df.head(20))

# ---------- Monthly loader (sum ALL numeric cols per row) ----------

MONTH_ITEM_KEYS = {"itemname","menuitem","item","product","sku","name"}

@st.cache_data
def load_monthly_excels(files: list) -> pd.DataFrame:
    if not files:
        return pd.DataFrame(columns=["month","Item Name","Count"])

    def normalize(s: str) -> str:
        return re.sub(r'[^a-z0-9]', '', str(s).strip().lower())

    frames = []
    for f in files:
        try:
            xl = pd.ExcelFile(f)
            chosen_df = None
            for sheet in xl.sheet_names:
                df_try = pd.read_excel(xl, sheet_name=sheet)
                if df_try.empty:
                    continue
                cols_norm = {c: normalize(c) for c in df_try.columns}
                item_col = next((c for c,n in cols_norm.items() if n in MONTH_ITEM_KEYS or any(k in n for k in MONTH_ITEM_KEYS)), None)
                if not item_col:
                    continue
                df2 = df_try.copy()
                num_cols = [c for c in df2.columns if c != item_col]
                for c in num_cols:
                    df2[c] = pd.to_numeric(df2[c], errors="coerce")
                num_cols = [c for c in num_cols if df2[c].notna().any()]
                if not num_cols:
                    continue
                df_sum = pd.DataFrame({
                    "Item Name": df2[item_col].astype(str).str.strip(),
                    "Count": df2[num_cols].fillna(0).sum(axis=1)
                })
                chosen_df = df_sum
                break
            if chosen_df is None:
                st.warning(f"Skipping {getattr(f,'name','uploaded file')}: no item/numeric columns found")
                continue
            chosen_df["Count"] = pd.to_numeric(chosen_df["Count"], errors="coerce").fillna(0)
            stem = Path(getattr(f,'name','Uploaded.xlsx')).stem
            month = stem.split('_')[0].split('-')[0]
            frames.append(chosen_df.assign(month=month))
        except Exception as e:
            st.warning(f"Skipping {getattr(f,'name','uploaded file')}: {e}")
    if not frames:
        return pd.DataFrame(columns=["month","Item Name","Count"])
    out = pd.concat(frames, ignore_index=True)
    out["Item Name"] = out["Item Name"].astype(str).str.strip()
    return out[["month","Item Name","Count"]]

# ---------- Recipe mapping ----------

RECIPE_ITEM_KEYS = {"item","itemname","menuitem","product","name"}
RECIPE_ING_KEYS  = {"ingredient","ingredients","ingredientname","component","material","ingredient_name"}
RECIPE_USE_KEYS  = {"usageperitem","usage","qtyper","qtyperitem","quantityperitem","amountperitem","amount","gramsperitem","ozperitem","peritem","useperitem","use","qtyperunit","qty_per","qty_per_item"}
RECIPE_UNIT_KEYS = {"unit","units","uom"}

def autodetect_recipe_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    cols_norm = {c: _norm(c) for c in df.columns}
    def pick(keys):
        for c,n in cols_norm.items():
            if n in keys or any(k in n for k in keys):
                return c
        return None
    c_item  = pick(RECIPE_ITEM_KEYS)
    c_ing   = pick(RECIPE_ING_KEYS)
    c_usage = pick(RECIPE_USE_KEYS)
    c_unit  = pick(RECIPE_UNIT_KEYS)
    return c_item, c_ing, c_usage, c_unit

def build_recipe_df(df: pd.DataFrame, c_item, c_ing, c_usage, c_unit) -> pd.DataFrame:
    out = pd.DataFrame({
        "item": df[c_item].astype(str).str.strip(),
        "ingredient": df[c_ing].astype(str).str.strip(),
        "usage_per_item": pd.to_numeric(df[c_usage], errors="coerce").fillna(0.0)
    })
    out["unit"] = df[c_unit].astype(str) if c_unit else ""
    out["ingredient"] = out["ingredient"].astype(str)
    return out[["item","ingredient","usage_per_item","unit"]]

# ---------- Shipments mapping ----------

SHIP_ING_KEYS = {"ingredient","ingredients","item","items","product","products","sku","name","itemname","menuitem"}
SHIP_TOTAL_KEYS = {"shipmentqty","totalquantity","totalqty","qtytotal","received","onhand","onhandqty","quantity","qty","receivedqty","total"}
SHIP_PER_KEYS = {"quantitypershipment","qtypershipment","qtyper","qtypercase","qtyperpack","caseqty","packqty","perpack","percase","qtyps"}
SHIP_NUM_KEYS = {"numberofshipments","numshipments","shipments","loads","batches","count","num","n"}
SHIP_UNIT_KEYS = {"unit","units","uom"}
SHIP_MONTH_KEYS = {"month","period"}

def read_shipments_any(file_like) -> pd.DataFrame:
    name = getattr(file_like, "name", "")
    if name.lower().endswith((".xlsx",".xls")):
        return pd.read_excel(file_like, sheet_name=0)
    else:
        return read_csv_any(file_like)

def autodetect_shipments(df: pd.DataFrame):
    cols_norm = {c: _norm(c) for c in df.columns}
    def pick(keys):
        for c,n in cols_norm.items():
            if n in keys or any(k in n for k in keys):
                return c
        return None
    c_ing   = pick(SHIP_ING_KEYS)
    c_unit  = pick(SHIP_UNIT_KEYS)
    c_month = pick(SHIP_MONTH_KEYS)
    c_total = pick(SHIP_TOTAL_KEYS)
    c_per   = pick(SHIP_PER_KEYS)
    c_num   = pick(SHIP_NUM_KEYS)
    return c_ing, c_unit, c_month, c_total, c_per, c_num

def build_shipments_df(df: pd.DataFrame, c_ing, c_unit, c_total, c_per, c_num, c_month=None) -> pd.DataFrame:
    if c_total:
        qty = pd.to_numeric(df[c_total], errors="coerce")
    elif c_per and c_num:
        qty = pd.to_numeric(df[c_per], errors="coerce") * pd.to_numeric(df[c_num], errors="coerce")
    else:
        candidates = []
        for c in df.columns:
            if c in {c_ing, c_unit, c_month}:
                continue
            v = pd.to_numeric(df[c], errors="coerce")
            if v.notna().sum() > 0:
                candidates.append((c, v.notna().sum()))
        if not candidates:
            raise ValueError("Couldn't infer quantity. Select columns manually below.")
        best = sorted(candidates, key=lambda t: t[1], reverse=True)[0][0]
        qty = pd.to_numeric(df[best], errors="coerce")
    out = pd.DataFrame({
        "ingredient": df[c_ing].astype(str).str.strip(),
        "shipment_qty": qty.fillna(0.0)
    })
    out["unit"] = df[c_unit].astype(str) if c_unit else ""
    if c_month is not None:
        out["month"] = df[c_month].astype(str).str.strip()
    return out[[c for c in ["ingredient","shipment_qty","unit","month"] if c in out.columns]]

# ---------- Sidebar uploads ----------

with st.sidebar:
    st.header("Uploads")
    up_monthlies = st.file_uploader("Monthly Excel files (auto-detect)", type=["xlsx"], accept_multiple_files=True)
    up_recipe = st.file_uploader("Recipe matrix CSV (auto-map; manual mapping if needed)", type=["csv"])
    up_shipments = st.file_uploader("Shipments file (CSV or Excel)", type=["csv","xlsx","xls"])

    st.markdown("---")
    st.header("Filters")
    months_filter = st.multiselect("Months", options=[], default=[])

sales = load_monthly_excels(up_monthlies)
if not sales.empty:
    with st.sidebar:
        all_months = sorted(sales["month"].unique().tolist())
        if not months_filter:
            months_filter = all_months
        months_filter = st.multiselect("Months", options=all_months, default=months_filter, key="months_refreshed")

# ---------- Recipe ----------

recipe = pd.DataFrame(columns=["item","ingredient","usage_per_item","unit"])
missing_recipe_reason = None
if up_recipe is not None:
    try:
        rraw = read_csv_any(up_recipe)
        rraw.columns = [c.strip() for c in rraw.columns]
        c_item, c_ing, c_usage, c_unit = autodetect_recipe_columns(rraw)
        with st.expander("Recipe matrix mapping", expanded=(c_item is None or c_ing is None or c_usage is None)):
            preview(rraw, "Preview: recipe CSV")
            item_sel = st.selectbox("Item column", options=rraw.columns, index=(rraw.columns.get_loc(c_item) if c_item in rraw.columns else 0))
            ing_sel  = st.selectbox("Ingredient column", options=rraw.columns, index=(rraw.columns.get_loc(c_ing) if c_ing in rraw.columns else 0))
            usage_sel= st.selectbox("Usage-per-item column", options=rraw.columns, index=(rraw.columns.get_loc(c_usage) if c_usage in rraw.columns else 0))
            unit_opts = ["<none>"] + list(rraw.columns)
            unit_sel = st.selectbox("Unit column (optional)", options=unit_opts, index=(unit_opts.index(c_unit) if c_unit in unit_opts else 0))
            recipe = build_recipe_df(rraw, item_sel, ing_sel, usage_sel, (None if unit_sel=="<none>" else unit_sel))
            recipe["ingredient"] = recipe["ingredient"].astype(str)
            st.success("Recipe mapping applied.")
        if recipe.empty:
            missing_recipe_reason = "Recipe produced no rows (check numeric usage column)."
        else:
            recipe["ingredient"] = recipe["ingredient"].astype(str)
    except Exception as e:
        missing_recipe_reason = f"Recipe matrix error: {e}"

# ---------- Complete-coverage Usage ----------

def compute_usage_force_complete(sales_df: pd.DataFrame, recipe_df: pd.DataFrame, default_usage: float = 1.0):
    if sales_df.empty:
        return pd.DataFrame(columns=["month","ingredient","est_usage"]), pd.DataFrame(), pd.DataFrame()

    s = sales_df.rename(columns={"Item Name":"item","Count":"count"})[["month","item","count"]].copy()
    s["count"] = pd.to_numeric(s["count"], errors="coerce").fillna(0)
    s["item_key"] = s["item"].map(canonicalize)

    # Map via recipe if present
    if not recipe_df.empty:
        r = recipe_df.copy()
        r["usage_per_item"] = pd.to_numeric(r["usage_per_item"], errors="coerce").fillna(0.0)
        r["item_key"] = r["item"].map(canonicalize)
        m = s.merge(r[["item_key","ingredient","usage_per_item"]], on="item_key", how="left", indicator=True)
    else:
        m = s.copy()
        m["ingredient"] = np.nan
        m["usage_per_item"] = np.nan
        m["_merge"] = "left_only"

    # Relaxed remap for unmatched
    unmatched_keys = sorted(m.loc[m["_merge"]=="left_only","item_key"].unique().tolist())
    rec_keys = {canonicalize(x):x for x in (recipe_df["item"].unique().tolist() if not recipe_df.empty else [])}
    remap = {}
    for k in unmatched_keys:
        best = best_token_overlap_match(k, rec_keys)
        if best is not None:
            remap[k] = best
    if remap and not recipe_df.empty:
        m2 = s.copy()
        m2["item_key"] = m2["item_key"].replace(remap)
        m2 = m2.merge(r[["item_key","ingredient","usage_per_item"]], on="item_key", how="left")
        keep_cols = ["month","item","count","item_key","ingredient","usage_per_item"]
        m = pd.concat([m2, m.loc[m["_merge"]=="left_only", keep_cols]], ignore_index=True)

    # Force-complete: turn *remaining* unmatched sales items into ingredients (ingredient=item, usage_per_item=default)
    add_rows = m[m["ingredient"].isna()][["month","item","count"]].copy()
    add_rows["ingredient"] = add_rows["item"]
    add_rows["usage_per_item"] = default_usage

    matched_rows = m[m["ingredient"].notna()][["month","item","count","ingredient","usage_per_item"]]
    m_final = pd.concat([matched_rows, add_rows], ignore_index=True)

    m_final["ingredient"] = m_final["ingredient"].astype(str)
    m_final["est_usage"] = m_final["count"] * m_final["usage_per_item"]
    use = m_final.groupby(["month","ingredient"], as_index=False)["est_usage"].sum()
    use["est_usage"] = use["est_usage"].round(0)

    diag_matched = matched_rows.groupby("item", as_index=False)["count"].sum().rename(columns={"count":"total_count"})
    diag_unmatched = add_rows.groupby("item", as_index=False)["count"].sum().rename(columns={"count":"total_count"})
    return use, diag_matched, diag_unmatched

# ---------- Shipments ----------

def read_shipments_any(file_like) -> pd.DataFrame:
    name = getattr(file_like, "name", "")
    if str(name).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file_like, sheet_name=0)
    else:
        return read_csv_any(file_like)

def _norm_name_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()

def _pick(df: pd.DataFrame, keys: set[str]) -> str | None:
    def _norm(c: str) -> str:
        return re.sub(r"[^a-z0-9]", "", c.lower())
    norm = {c: _norm(c) for c in df.columns}
    for c, n in norm.items():
        if n in keys or any(k in n for k in keys):
            return c
    return None

SHIP_ING_KEYS  = {"ingredient","ingredients","item","items","product","name","sku","itemname","menuitem"}
SHIP_UNIT_KEYS = {"unit","units","uom"}
SHIP_MONTH_KEYS= {"month","period"}
SHIP_TOTAL_KEYS= {"shipmentqty","totalquantity","totalqty","received","onhand","onhandqty","quantity","qty","receivedqty","total"}
SHIP_PER_KEYS  = {"quantitypershipment","qtypershipment","qtyper","qtypercase","qtyperpack","caseqty","packqty","perpack","percase","qtyps"}
SHIP_NUM_KEYS  = {"numberofshipments","numshipments","shipments","loads","batches","count","num","n"}

shipments = pd.DataFrame(columns=["ingredient","shipment_qty","unit","month"])
alias_map = {}

if up_shipments is not None:
    try:
        sraw = read_shipments_any(up_shipments)
        sraw.columns = [c.strip() for c in sraw.columns]

        auto_ing   = _pick(sraw, SHIP_ING_KEYS)
        auto_unit  = _pick(sraw, SHIP_UNIT_KEYS)
        auto_month = _pick(sraw, SHIP_MONTH_KEYS)
        auto_total = _pick(sraw, SHIP_TOTAL_KEYS)
        auto_per   = _pick(sraw, SHIP_PER_KEYS)
        auto_num   = _pick(sraw, SHIP_NUM_KEYS)

        with st.expander("Shipments mapping", expanded=True):
            preview(sraw, "Preview: shipments (first rows)")

            ing_sel   = st.selectbox("Ingredient/Item column", options=sraw.columns, index=(sraw.columns.get_loc(auto_ing) if auto_ing in sraw.columns else 0))
            unit_opts = ["<none>"] + list(sraw.columns)
            unit_sel  = st.selectbox("Unit column (optional)", options=unit_opts, index=(unit_opts.index(auto_unit) if auto_unit in unit_opts else 0))

            st.markdown("**How to compute shipment quantity**")
            qty_mode = st.radio("Quantity mode", ["Total quantity column", "Qty per shipment × #shipments"], horizontal=True)

            total_sel = None
            per_sel = None
            num_sel = None
            if qty_mode == "Total quantity column":
                total_opts = ["<none>"] + list(sraw.columns)
                total_sel  = st.selectbox("Total quantity column", options=total_opts, index=(total_opts.index(auto_total) if auto_total in total_opts else 0))
            else:
                per_opts = ["<none>"] + list(sraw.columns)
                num_opts = ["<none>"] + list(sraw.columns)
                per_sel  = st.selectbox("Qty per shipment column", options=per_opts, index=(per_opts.index(auto_per) if auto_per in per_opts else 0))
                num_sel  = st.selectbox("# of shipments column",   options=num_opts, index=(num_opts.index(auto_num) if auto_num in num_opts else 0))

            month_sel = None
            if auto_month:
                all_opts = ["<none>"] + list(sraw.columns)
                month_sel = st.selectbox("Month column (optional)", options=all_opts, index=(all_opts.index(auto_month) if auto_month in all_opts else 0))
                if month_sel == "<none>":
                    month_sel = None

            alias_file = st.file_uploader("Optional: Ingredient alias CSV (columns: from,to)", type=["csv"], key="alias_upload_ship")
            if alias_file is not None:
                try:
                    alias_df = read_csv_any(alias_file)
                    alias_df.columns = [c.strip().lower() for c in alias_df.columns]
                    if {"from","to"}.issubset(alias_df.columns):
                        alias_map = dict(zip(alias_df["from"].astype(str).str.strip(), alias_df["to"].astype(str).str.strip()))
                        st.success(f"Loaded {len(alias_map)} alias mappings.")
                    else:
                        st.warning("Alias CSV must contain columns: from, to")
                except Exception as e:
                    st.warning(f"Alias CSV read error: {e}")

            # Build shipments dataframe
            if qty_mode == "Total quantity column":
                qty_series = pd.to_numeric(sraw[total_sel], errors="coerce") if (total_sel and total_sel != "<none>") else pd.Series([np.nan]*len(sraw))
            else:
                per_series = pd.to_numeric(sraw[per_sel], errors="coerce") if (per_sel and per_sel != "<none>") else pd.Series([np.nan]*len(sraw))
                num_series = pd.to_numeric(sraw[num_sel], errors="coerce") if (num_sel and num_sel != "<none>") else pd.Series([np.nan]*len(sraw))
                qty_series = per_series * num_series

            tmp = pd.DataFrame({
                "ingredient": _norm_name_series(sraw[ing_sel]),
                "shipment_qty": pd.to_numeric(qty_series, errors="coerce").fillna(0.0),
            })
            if unit_sel and unit_sel != "<none>":
                tmp["unit"] = _norm_name_series(sraw[unit_sel])
            else:
                tmp["unit"] = ""
            if month_sel:
                tmp["month"] = _norm_name_series(sraw[month_sel])
            else:
                tmp["month"] = ""

            if alias_map:
                tmp["ingredient"] = tmp["ingredient"].replace(alias_map)

            shipments = tmp.copy()
            st.success("Shipments mapping applied.")
    except Exception as e:
        st.error(f"Shipments error: {e}")

# ---------- Compute usage (force-complete) ----------

include_unmatched_default_usage = st.sidebar.number_input("Default usage per unmatched item", min_value=0.0, value=1.0, step=0.5)
usage, diag_matched, diag_unmatched = compute_usage_force_complete(sales, recipe, include_unmatched_default_usage)

# ---------- Ingredient Master (union of everything: recipe, shipments, sales-as-ingredient) ----------

ing_parts = []
if not recipe.empty:
    ing_parts.append(recipe[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
if not shipments.empty:
    ing_parts.append(shipments[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
if not usage.empty:
    ing_parts.append(usage[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
ingredient_master = pd.concat(ing_parts, ignore_index=True).drop_duplicates().sort_values("ingredient").reset_index(drop=True) if ing_parts else pd.DataFrame(columns=["ingredient"])

# ---------- Coverage panel ----------

with st.expander("Coverage diagnostics", expanded=False):
    st.write(f"- Sales items: **{sales['Item Name'].nunique() if not sales.empty else 0}**")
    st.write(f"- Recipe items: **{recipe['item'].nunique() if not recipe.empty else 0}**, recipe ingredients: **{recipe['ingredient'].nunique() if not recipe.empty else 0}**")
    st.write(f"- Shipments ingredients: **{shipments['ingredient'].nunique() if not shipments.empty else 0}**")
    st.write(f"- Ingredient master (union): **{ingredient_master['ingredient'].nunique() if not ingredient_master.empty else 0}**")
    st.write(f"- Matched items: **{len(diag_matched)}** • Unmatched items (auto-added): **{len(diag_unmatched)}**")
    st.dataframe(diag_unmatched.head(30))

# ---------- Tabs ----------

tab_sales, tab_usage, tab_ship, tab_reorder, tab_forecast = st.tabs(["Sales","Estimated Usage","Shipments vs Usage","Reorder Point","Forecast"])

# Sales
with tab_sales:
    st.subheader("Monthly Sales by Item")
    if sales.empty:
        st.warning("Upload monthly Excel files.")
    else:
        s_view = sales[sales["month"].isin(months_filter)] if months_filter else sales
        view = s_view.groupby(["month","Item Name"], as_index=False)["Count"].sum()
        chart = alt.Chart(view).mark_bar().encode(
            x=alt.X("Count:Q", axis=alt.Axis(format="~s")),
            y=alt.Y("Item Name:N", sort='-x'),
            color="month:N",
            tooltip=["month","Item Name", alt.Tooltip("Count:Q", format=",")]
        ).properties(height=600)
        st.altair_chart(chart, use_container_width=True)
        _show_df(view.sort_values(["month","Count"], ascending=[True, False]))

# Estimated Usage
with tab_usage:
    st.subheader("Estimated Ingredient Usage")
    if usage.empty:
        st.warning("Upload monthly Excel files.")
    else:
        u = usage[usage["month"].isin(months_filter)] if months_filter else usage
        u_month = u.groupby(["month","ingredient"], as_index=False)["est_usage"].sum()
        months_order = sorted(u_month["month"].unique().tolist())
        u_pivot = u_month.pivot(index="ingredient", columns="month", values="est_usage").fillna(0)
        totals = u_pivot.sum(axis=1, numeric_only=True).rename("est_usage").reset_index()
        u_agg = ingredient_master.merge(totals, on="ingredient", how="left").fillna({"est_usage": 0}).sort_values("est_usage", ascending=False)
        chart2 = alt.Chart(u_agg).mark_bar().encode(
            x=alt.X("est_usage:Q", axis=alt.Axis(format="~s")),
            y=alt.Y("ingredient:N", sort='-x'),
            tooltip=["ingredient", alt.Tooltip("est_usage:Q", format=",")]
        ).properties(height=600)
        st.altair_chart(chart2, use_container_width=True)
        _show_df(u_agg.merge(u_pivot.apply(pd.to_numeric, errors="ignore"), on="ingredient", how="left"))

# Shipments vs Usage
with tab_ship:
    st.subheader("Shipments vs Estimated Usage")

    if usage.empty and shipments.empty:
        st.info("Upload monthly sales + recipe (for usage) and the shipments file.")
    else:
        # Ingredient master from union
        ing_parts = []
        if not recipe.empty:
            ing_parts.append(recipe[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
        if not shipments.empty:
            ing_parts.append(shipments[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
        if not usage.empty:
            ing_parts.append(usage[["ingredient"]].dropna().assign(ingredient=lambda d: d["ingredient"].astype(str)))
        ingredient_master = (
            pd.concat(ing_parts, ignore_index=True).drop_duplicates()
            if ing_parts else pd.DataFrame(columns=["ingredient"])
        )

        # Alias already applied; now fuzzy-align shipment names to master
        if not ingredient_master.empty and not shipments.empty:
            cand = {k: k for k in ingredient_master["ingredient"].astype(str).unique()}
            renamed = {}
            for nm in shipments["ingredient"].astype(str).unique():
                best = best_token_overlap_match(nm, cand)
                if best is not None and best != nm:
                    renamed[nm] = best
            if renamed:
                shipments["ingredient"] = shipments["ingredient"].replace(renamed)
            st.caption(f"Shipments aligned: {len(renamed)} name(s) normalized")

        # Filter by months if possible
        u = usage.copy()
        if months_filter:
            u = u[u["month"].isin(months_filter)]
        use_total = u.groupby("ingredient", as_index=False)["est_usage"].sum()

        s = shipments.copy()
        if "month" in s.columns and s["month"].notna().any() and months_filter:
            s = s[s["month"].isin(months_filter)]
        ship_total = s.groupby(["ingredient","unit"], as_index=False)["shipment_qty"].sum() if not s.empty else pd.DataFrame(columns=["ingredient","unit","shipment_qty"])

        base_tbl = ingredient_master.merge(use_total, on="ingredient", how="left")
        comp = base_tbl.merge(ship_total, on="ingredient", how="left")
        comp["unit"] = comp.get("unit").astype(str).fillna("")
        comp["est_usage"] = pd.to_numeric(comp["est_usage"], errors="coerce").fillna(0).round(0)
        comp["shipment_qty"] = pd.to_numeric(comp["shipment_qty"], errors="coerce").fillna(0).round(0)
        comp["net (shipment - usage)"] = comp["shipment_qty"] - comp["est_usage"]

        _show_df(comp.sort_values("net (shipment - usage)"))
# Reorder Point
with tab_reorder:
    st.subheader("Reorder Point (ROP)")
    lead_time_days = st.number_input("Lead time (days)", value=7, min_value=1, step=1)
    service_level = st.slider("Service level target", 0.50, 0.999, 0.95)

    def z_from_service_level(p: float) -> float:
        p = min(max(p, 1e-9), 1-1e-9)
        a = [ -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,  1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00 ]
        b = [ -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,  6.680131188771972e+01, -1.328068155288572e+01 ]
        c = [ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00 ]
        d = [  7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,  3.754408661907416e+00 ]
        plow  = 0.02425
        phigh = 1 - plow
        if p < plow:
            q = np.sqrt(-2*np.log(p))
            return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        if phigh < p:
            q = np.sqrt(-2*np.log(1-p))
            return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        q = p - 0.5; r = q*q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

    if usage.empty:
        st.info("Upload Sales to compute usage first.")
    else:
        ts = usage.pivot_table(index="month", columns="ingredient", values="est_usage", aggfunc="sum").fillna(0)
        # guarantee columns for all
        for ing in ingredient_master["ingredient"].tolist():
            if ing not in ts.columns:
                ts[ing] = 0
        ts = ts[sorted(ts.columns)]
        z = z_from_service_level(service_level)
        rows = []
        for ing in ts.columns:
            series = ts[ing]
            daily_rate = series.mean() / 30.0
            daily_std  = series.std(ddof=0) / 30.0
            rop = daily_rate * lead_time_days + z * daily_std * np.sqrt(lead_time_days)
            rows.append({"ingredient": ing, "ROP (units)": round(rop), "Avg Daily Demand": daily_rate, "Std Daily Demand": daily_std})
        rop_df = pd.DataFrame(rows).sort_values("ROP (units)", ascending=False)
        _show_df(rop_df, extra_fmt={"ROP (units)": "{:,.0f}", "Avg Daily Demand": "{:,.2f}", "Std Daily Demand": "{:,.2f}"})

# Forecast
with tab_forecast:
    st.subheader("One-step EWMA Forecast")
    if usage.empty:
        st.info("Upload Sales to compute usage first.")
    else:
        ts_fc = usage.pivot_table(index="month", columns="ingredient", values="est_usage", aggfunc="sum").fillna(0)
        for ing in ingredient_master["ingredient"].tolist():
            if ing not in ts_fc.columns:
                ts_fc[ing] = 0
        ts_fc = ts_fc[sorted(ts_fc.columns)]
        span = st.slider("Smoothing span (EWMA)", 2, 8, 3)
        rows = []
        for ing in ts_fc.columns:
            s = pd.Series(ts_fc[ing])
            fc = s.ewm(span=span, adjust=False).mean().iloc[-1] if len(s) else 0.0
            rows.append({"ingredient": ing, "forecast_next": float(fc), "last_observed": float(s.iloc[-1]) if len(s) else 0.0})
        fdf = pd.DataFrame(rows).sort_values("forecast_next", ascending=False)
        _show_df(fdf, extra_fmt={"forecast_next": "{:,.0f}", "last_observed": "{:,.0f}"})
