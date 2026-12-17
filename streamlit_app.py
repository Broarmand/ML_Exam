"""
Unsupervised Learning CAT – deployed models
Q1: Isoko Supermarket customer segmentation (K-Means, k = 4)
Q2: Rwanda maize farm segmentation (K-Means, k = 3)

Run locally:   streamlit run streamlit_app.py
"""
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
SEED = 42

st.set_page_config(page_title="Unsupervised Learning CAT", page_icon="📊", layout="wide")

# =====================================================================
# Model loading: use the saved .joblib model; if it cannot be loaded
# (e.g. saved with another scikit-learn version), rebuild it from the
# CSV with exactly the same steps as the notebook.
# =====================================================================
def _try_load(path):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")            # treat version-mismatch warnings as failure
            return joblib.load(path), "saved model file"
    except Exception:
        return None, None


# ---------------- Q1: Isoko ----------------
ISOKO_NUM = ["Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF",
             "MoMoPayment_Percent", "Distance_km", "Membership_Months"]
ISOKO_LABELS = {"Age": "Age (years)", "MonthlyIncome_RWF": "Monthly income (RWF)", "VisitsPerMonth": "Visits per month",
                "AvgBasket_RWF": "Average basket (RWF)", "MoMoPayment_Percent": "MoMo payment (%)",
                "Distance_km": "Distance to shop (km)", "Membership_Months": "Membership (months)"}
ISOKO_PROMO = {
    "Young Digital Starters": "MoMo cash-back, low-cost starter packs, SMS/social-media offers, 'visit 5×, get a reward'.",
    "Loyal Neighbourhood Regulars": "Loyalty points per visit and discounts on daily staples; reach them with posters and phone calls.",
    "Mid-Income Family Shoppers": "Weekend family bundles and 'buy more, save more' offers to grow the basket.",
    "Affluent Big-Basket Shoppers": "Premium products, VIP card, free home delivery or click-and-collect."}


def isoko_clean():
    raw = pd.read_csv(HERE / "isoko_customers.csv")
    df = raw.drop_duplicates().reset_index(drop=True)
    pre = StandardScaler()
    df[ISOKO_NUM] = pre.inverse_transform(KNNImputer(n_neighbors=5).fit_transform(pre.fit_transform(df[ISOKO_NUM])))
    df["Age"] = df.Age.round().astype(int)
    return df


def isoko_train():
    df = isoko_clean()
    scaler = StandardScaler(); X = scaler.fit_transform(df[ISOKO_NUM])
    kmeans = KMeans(4, n_init=20, random_state=SEED).fit(X)
    df["KMeans"] = kmeans.labels_
    c = df.groupby("KMeans")[ISOKO_NUM].mean()
    rich = c.MonthlyIncome_RWF.idxmax(); loyal = c.drop(rich).VisitsPerMonth.idxmax()
    young = c.drop([rich, loyal]).Age.idxmin(); mid = c.drop([rich, loyal, young]).index[0]
    names = {young: "Young Digital Starters", loyal: "Loyal Neighbourhood Regulars",
             mid: "Mid-Income Family Shoppers", rich: "Affluent Big-Basket Shoppers"}
    order = list(names.values()); df["Segment"] = df.KMeans.map(names)
    profile = df.groupby("Segment")[ISOKO_NUM].mean().round(1).loc[order]
    profile.insert(0, "Customers", df.Segment.value_counts())
    profile.insert(1, "% customers", (df.Segment.value_counts(normalize=True) * 100).round(1))
    return {"scaler": scaler, "kmeans": kmeans, "pca": PCA(2).fit(X), "features": ISOKO_NUM, "names": names,
            "promo": ISOKO_PROMO, "profile": profile, "ranges": df[ISOKO_NUM].agg(["min", "median", "max"]).to_dict()}


@st.cache_resource
def isoko_model():
    m, src = _try_load(HERE / "isoko_segment_model.joblib")
    if m is None:
        m, src = isoko_train(), "rebuilt from isoko_customers.csv"
    return m, src


@st.cache_data
def isoko_data():
    return isoko_clean()


# ---------------- Q2: Maize ----------------
MAIZE_NUM = ["Rainfall_mm", "Average_Temperature_C", "Soil_pH", "Fertilizer_kg_per_ha",
             "Farm_Size_ha", "Maize_Yield_tonnes_per_ha"]
MAIZE_FEATURES = ["Rainfall_mm", "Average_Temperature_C", "Soil_pH", "Fertilizer_kg_per_ha",
                  "Log_Farm_Size", "Maize_Yield_tonnes_per_ha"]
MAIZE_LABELS = {"Rainfall_mm": "Rainfall (mm/season)", "Average_Temperature_C": "Average temperature (°C)",
                "Soil_pH": "Soil pH", "Fertilizer_kg_per_ha": "Fertiliser (kg/ha)", "Farm_Size_ha": "Farm size (ha)",
                "Maize_Yield_tonnes_per_ha": "Last maize yield (t/ha)"}
MAIZE_ADVICE = {
    "A: High-input, high-yield": "Link to cooperatives and markets, improve post-harvest storage, use the farm as a demonstration plot.",
    "B: Hot & dry": "Use drought-tolerant / early-maturing seed, harvest rain water, add supplemental irrigation, follow SMS weather alerts.",
    "C: Cool & wet, low-input": "Increase fertiliser and switch to certified seed through input credit or subsidy; join farmer-promoter demonstrations."}


def maize_clean():
    raw = pd.read_csv(HERE / "rwanda_maize_yield_simulated.csv")
    df = raw.drop_duplicates().reset_index(drop=True)
    for c in ["Seed_Variety", "Irrigation_Type", "Soil_Type"]:
        df[c] = df[c].str.title()
    df[MAIZE_NUM] = df[MAIZE_NUM].fillna(df[MAIZE_NUM].median())
    df["Seed_Variety"] = df.Seed_Variety.fillna(df.Seed_Variety.mode()[0])
    df["Log_Farm_Size"] = np.log1p(df.Farm_Size_ha)
    return df


def maize_train():
    df = maize_clean()
    scaler = StandardScaler(); X = scaler.fit_transform(df[MAIZE_FEATURES])
    kmeans = KMeans(3, n_init=20, random_state=SEED).fit(X)
    df["KMeans"] = kmeans.labels_
    c = df.groupby("KMeans")[MAIZE_NUM].mean()
    hi = c.Fertilizer_kg_per_ha.idxmax(); hot = c.drop(hi).Average_Temperature_C.idxmax(); cool = c.drop([hi, hot]).index[0]
    names = {hi: "A: High-input, high-yield", hot: "B: Hot & dry", cool: "C: Cool & wet, low-input"}
    df["Segment"] = df.KMeans.map(names)
    profile = df.groupby("Segment")[MAIZE_NUM].mean().round(2)
    profile.insert(0, "Farms", df.Segment.value_counts())
    profile.insert(1, "% farms", (df.Segment.value_counts(normalize=True) * 100).round(1))
    return {"scaler": scaler, "kmeans": kmeans, "pca": PCA(2).fit(X), "features": MAIZE_FEATURES, "names": names,
            "advice": MAIZE_ADVICE, "profile": profile, "ranges": df[MAIZE_NUM].agg(["min", "median", "max"]).to_dict()}


@st.cache_resource
def maize_model():
    m, src = _try_load(HERE / "maize_segment_model.joblib")
    if m is None:
        m, src = maize_train(), "rebuilt from rwanda_maize_yield_simulated.csv"
    return m, src


@st.cache_data
def maize_data():
    return maize_clean()


# =====================================================================
# Shared helpers
# =====================================================================
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]


def pca_plot(m, X_train, labels_train, new_points=None, xlabel="PC1", ylabel="PC2", star_label="New"):
    """Scatter of training data in PCA space, coloured by segment, with optional new points as red stars."""
    P = m["pca"].transform(X_train)
    names = m["names"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, k in enumerate(sorted(names)):
        mask = labels_train == k
        ax.scatter(P[mask, 0], P[mask, 1], s=14, alpha=0.45, color=COLORS[i % 4], label=names[k])
    cent = m["pca"].transform(m["kmeans"].cluster_centers_)
    ax.scatter(cent[:, 0], cent[:, 1], s=180, marker="X", c="black", label="Centroids")
    if new_points is not None:
        Q = m["pca"].transform(new_points)
        ax.scatter(Q[:, 0], Q[:, 1], s=260, marker="*", c="red", edgecolors="white", label=star_label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def range_warning(m, values):
    R = m["ranges"]
    out = [c for c, v in values.items() if not R[c]["min"] <= v <= R[c]["max"]]
    if out:
        st.warning("Outside the range of the training data: " + ", ".join(out) + ". Treat the result with caution.")


def batch_section(required, template_df, predict_fn, file_name):
    st.write("Upload a CSV with these columns (extra columns are kept):")
    st.code(", ".join(required))
    st.download_button("Download an example CSV", template_df.to_csv(index=False).encode(), "example_" + file_name, "text/csv")
    up = st.file_uploader("CSV file", type="csv", key=file_name)
    if up is None:
        return
    try:
        data = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read the file: {e}"); return
    missing = [c for c in required if c not in data.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing)); return
    ok = data[required].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    if (~ok).any():
        st.warning(f"{(~ok).sum()} row(s) have empty or non-numeric values and were skipped.")
    data = data[ok].copy()
    data[required] = data[required].astype(float)
    if data.empty:
        return
    data["Segment"] = predict_fn(data[required].astype(float))
    st.success(f"Segmented {len(data)} rows.")
    st.dataframe(data)
    st.bar_chart(data.Segment.value_counts(), height=250)
    st.download_button("Download results", data.to_csv(index=False).encode(), "segmented_" + file_name, "text/csv")


# =====================================================================
# Pages
# =====================================================================
def page_home():
    st.title("📊 Unsupervised Learning CAT – Deployed Models")
    st.markdown("**RP Kigali College – ICT Department**  \n"
                "By **Armand Ikirezi** (26RP01866) and **Mariam Nyirarukundo** (26RP01395)")
    st.write("This app deploys the two clustering models built in the CAT. Choose a question in the sidebar, "
             "enter new data, and the trained K-Means model assigns it to a segment with a recommended action.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🛒 Question 1 – Isoko Supermarket")
        st.write("Segments customers into **4 groups** from 7 shopping features (K-Means, k = 4). "
                 "Validated with hierarchical clustering (ARI = 1.0) and PCA (2 components ≈ 89 % of variance).")
    with c2:
        st.subheader("🌽 Question 2 – Rwanda maize farms")
        st.write("Segments farms into **3 groups** from climate, soil, inputs and yield (K-Means, k = 3) "
                 "to target extension advice. Uses a simulated dataset with no personal data.")
    st.info("How the model works: each input is scaled with the saved StandardScaler, then the saved K-Means model "
            "puts it in the nearest cluster centre. The PCA chart shows where the new record sits among the training data.")
    st.caption(f"Model sources – Q1: {isoko_model()[1]} · Q2: {maize_model()[1]}")


def page_isoko():
    m, _ = isoko_model()
    R = m["ranges"]; med = lambda c: float(R[c]["median"])
    st.title("🛒 Isoko Supermarket – Customer Segmentation")
    tab1, tab2, tab3 = st.tabs(["Predict one customer", "Segment a CSV file", "Explore the segments"])

    with tab1:
        with st.form("customer"):
            c1, c2 = st.columns(2)
            cid = c1.text_input("Customer ID / name", "New customer")
            age = c2.number_input("Age", 16, 90, int(med("Age")))
            income = c1.number_input("Monthly income (RWF)", 0, 5_000_000, int(med("MonthlyIncome_RWF")), 10_000)
            visits = c2.number_input("Visits per month", 0, 40, int(med("VisitsPerMonth")))
            basket = c1.number_input("Average basket (RWF)", 0, 300_000, int(med("AvgBasket_RWF")), 500)
            momo = c2.slider("MoMo payment (%)", 0, 100, int(med("MoMoPayment_Percent")))
            distance = c1.number_input("Distance to shop (km)", 0.0, 50.0, med("Distance_km"), 0.1)
            member = c2.number_input("Membership (months)", 0, 240, int(med("Membership_Months")))
            go = st.form_submit_button("Find segment", type="primary")
        if go:
            values = dict(zip(ISOKO_NUM, [age, income, visits, basket, momo, distance, member]))
            row = pd.DataFrame([values])[m["features"]]
            z = m["scaler"].transform(row)
            seg = m["names"][int(m["kmeans"].predict(z)[0])]
            st.success(f"**{cid}** belongs to segment **{seg}**")
            st.info(f"**Recommended promotion:** {m['promo'][seg]}")
            range_warning(m, values)
            a, b = st.columns([1, 1.3])
            with a:
                comp = m["profile"].loc[[seg], m["features"]].T
                comp.columns = ["Segment average"]; comp["This customer"] = list(values.values())
                comp.index = [ISOKO_LABELS[i] for i in comp.index]
                st.dataframe(comp.round(1))
            with b:
                df = isoko_data(); Xt = m["scaler"].transform(df[m["features"]])
                st.pyplot(pca_plot(m, Xt, m["kmeans"].predict(Xt), z, "PC1 – loyalty & tradition",
                                   "PC2 – spending power", "This customer"))

    with tab2:
        def predict(X):
            lab = m["kmeans"].predict(m["scaler"].transform(X[m["features"]]))
            return [m["names"][int(k)] for k in lab]
        example = pd.DataFrame([[22, 110000, 4, 4500, 85, 2.0, 8], [52, 230000, 16, 6500, 20, 1.0, 50],
                                [38, 380000, 6, 18000, 55, 3.5, 28], [46, 950000, 5, 55000, 70, 7.0, 35]], columns=ISOKO_NUM)
        example.insert(0, "CustomerID", ["N001", "N002", "N003", "N004"])
        batch_section(ISOKO_NUM, example, predict, "customers.csv")

    with tab3:
        st.subheader("Segment profiles (training data)")
        st.dataframe(m["profile"])
        st.dataframe(pd.DataFrame({"Recommended promotion": m["promo"]}))
        df = isoko_data(); Xt = m["scaler"].transform(df[m["features"]])
        st.pyplot(pca_plot(m, Xt, m["kmeans"].predict(Xt), None, "PC1 – loyalty & tradition", "PC2 – spending power"))


def page_maize():
    m, _ = maize_model()
    R = m["ranges"]; med = lambda c: float(R[c]["median"])
    st.title("🌽 Rwanda Maize Farm Segmentation")
    tab1, tab2, tab3 = st.tabs(["Predict one farm", "Segment a CSV file", "Explore the segments"])

    def to_X(df_num):
        X = df_num.copy()
        X["Log_Farm_Size"] = np.log1p(X["Farm_Size_ha"])
        return X[m["features"]]

    with tab1:
        with st.form("farm"):
            c1, c2 = st.columns(2)
            farm = c1.text_input("Farmer / Farm ID", "New farm")
            rain = c2.number_input("Rainfall (mm/season)", 300.0, 2500.0, med("Rainfall_mm"), 10.0)
            temp = c1.number_input("Average temperature (°C)", 10.0, 35.0, med("Average_Temperature_C"), 0.1)
            ph = c2.number_input("Soil pH", 3.5, 9.0, med("Soil_pH"), 0.1)
            fert = c1.number_input("Fertiliser (kg/ha)", 0.0, 400.0, med("Fertilizer_kg_per_ha"), 1.0)
            size = c2.number_input("Farm size (ha)", 0.05, 20.0, med("Farm_Size_ha"), 0.05)
            yld = c1.number_input("Last maize yield (t/ha)", 0.0, 15.0, med("Maize_Yield_tonnes_per_ha"), 0.1)
            go = st.form_submit_button("Find segment", type="primary")
        if go:
            values = dict(zip(MAIZE_NUM, [rain, temp, ph, fert, size, yld]))
            z = m["scaler"].transform(to_X(pd.DataFrame([values])))
            seg = m["names"][int(m["kmeans"].predict(z)[0])]
            st.success(f"**{farm}** belongs to segment **{seg}**")
            st.info(f"**Recommended advice:** {m['advice'][seg]}")
            range_warning(m, values)
            a, b = st.columns([1, 1.3])
            with a:
                comp = m["profile"].loc[[seg]].drop(columns=["Farms", "% farms"]).T
                comp.columns = ["Segment average"]; comp["This farm"] = [values[c] for c in comp.index]
                comp.index = [MAIZE_LABELS[i] for i in comp.index]
                st.dataframe(comp.round(2))
            with b:
                df = maize_data(); Xt = m["scaler"].transform(df[m["features"]])
                st.pyplot(pca_plot(m, Xt, m["kmeans"].predict(Xt), z, "PC1 – input & productivity",
                                   "PC2 – climate", "This farm"))
        st.caption("Note: the maize segments overlap (silhouette ≈ 0.13), so farms near a boundary could fit two segments.")

    with tab2:
        def predict(X):
            lab = m["kmeans"].predict(m["scaler"].transform(to_X(X)))
            return [m["names"][int(k)] for k in lab]
        example = pd.DataFrame([[1100, 21, 6.3, 130, 0.8, 6.5], [800, 24.5, 6.0, 60, 1.0, 4.2],
                                [1300, 19, 5.5, 20, 1.2, 3.8]], columns=MAIZE_NUM)
        example.insert(0, "Farm_ID", ["F001", "F002", "F003"])
        batch_section(MAIZE_NUM, example, predict, "farms.csv")

    with tab3:
        st.subheader("Segment profiles (training data)")
        st.dataframe(m["profile"])
        st.dataframe(pd.DataFrame({"Recommended advice": m["advice"]}))
        df = maize_data(); Xt = m["scaler"].transform(df[m["features"]])
        st.pyplot(pca_plot(m, Xt, m["kmeans"].predict(Xt), None, "PC1 – input & productivity", "PC2 – climate"))


PAGES = {"🏠 Home": page_home, "🛒 Q1 – Isoko customers": page_isoko, "🌽 Q2 – Maize farms": page_maize}
choice = st.sidebar.radio("Choose a page", list(PAGES))
st.sidebar.markdown("---")
st.sidebar.caption("Unsupervised Learning CAT · K-Means, hierarchical clustering and PCA")
PAGES[choice]()
