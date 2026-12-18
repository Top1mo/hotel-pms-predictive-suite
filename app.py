"""Hotel booking ML app (City Hotel, H2.csv). Run: streamlit run app.py

Pick a task in the sidebar (Clustering / Classification / Regression), then a model and its version.
Every prediction uses the SAVED pipelines in artifacts/ (nothing is retrained here).
Result tables and figures are read from outputs/.
"""
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing.common import SOURCE_FEATURES, task_data

ROOT = Path(__file__).resolve().parent
ART, OUT = ROOT / "artifacts", ROOT / "outputs"
CL_TABLES, CL_FIGS = OUT / "clustering" / "tables", OUT / "clustering" / "figures"

# ---------------------------------------------------------------- models the app knows about
# For every model: its saved file per version, and the command that creates it.
MODELS = {
    "Clustering": {
        "K-Means": {"tuned": "clustering/kmeans.joblib", "baseline": "clustering/kmeans_baseline.joblib",
                    "key": "kmeans", "cmd": "python -m src.clustering.kmeans_baseline  then  python -m src.clustering.kmeans_tuned"},
        "Gaussian Mixture (GMM)": {"tuned": "clustering/gmm.joblib", "baseline": "clustering/gmm_baseline.joblib",
                                   "key": "gmm", "cmd": "python -m src.clustering.gmm_baseline  then  python -m src.clustering.gmm_tuned"},
        "Agglomerative": {"tuned": "clustering/agglomerative.joblib", "baseline": "clustering/agglomerative_baseline.joblib",
                          "key": "agglomerative", "cmd": "python -m src.clustering.agglomerative_baseline  then  python -m src.clustering.agglomerative_tuned"},
    },
    "Classification": {
        "Logistic Regression": {"tuned": "classification/logistic_tuned.joblib", "baseline": "classification/logistic_baseline.joblib",
                                "key": "logistic", "cmd": "python -m src.classification.train"},
        "Random Forest": {"tuned": "classification/random_forest_tuned.joblib", "baseline": "classification/random_forest_baseline.joblib",
                          "key": "random_forest", "cmd": "python -m src.classification.train"},
        "XGBoost": {"tuned": "classification/xgboost_tuned.joblib", "baseline": "classification/xgboost_baseline.joblib",
                    "key": "xgboost", "cmd": "python -m src.classification.train"},
    },
    # Regression: tuned = the teammates' final models; baselines from src/regression/save_baselines.py.
    # All live in artifacts/regression/ (the notebooks save tuned models to artifacts/, see model_path).
    "Regression": {
        "Linear Regression": {"tuned": "regression/linear_regression.joblib", "key": "linear_regression",
                              "cmd": "run src/regression/linear_regression.ipynb"},
        "Ridge": {"tuned": "regression/ridge.joblib", "baseline": "regression/ridge_baseline.joblib", "key": "ridge",
                  "cmd": "run src/regression/ridge.ipynb  (baseline: python -m src.regression.save_baselines)"},
        "XGBoost": {"tuned": "regression/xgboost.joblib", "baseline": "regression/xgboost_baseline.joblib", "key": "xgboost",
                    "cmd": "run src/regression/xgboost.ipynb  (baseline: python -m src.regression.save_baselines)"},
        "Random Forest": {"tuned": "regression/random_forest_adr.joblib", "baseline": "regression/random_forest_adr_baseline.joblib",
                          "key": "random_forest",
                          "cmd": "python -m src.regression.random_forest --final  (baseline: python -m src.regression.save_baselines)"},
    },
}
TASK_LABELS = {"Overview": "🏨 Dataset & overview", "Clustering": "🔵 Clustering (segments)",
               "Classification": "🟠 Classification (IsCanceled)", "Regression": "🟢 Regression (ADR)"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
NONE = "(none)"
# Full-width tables/images: new Streamlit uses width="stretch", older versions use_container_width.
WIDE = ({"width": "stretch"} if tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)
        else {"use_container_width": True})
RANGES = {"LeadTime": (0, 800), "ArrivalDateDayOfMonth": (1, 31), "StaysInWeekendNights": (0, 20),
          "StaysInWeekNights": (0, 50), "Adults": (0, 10), "Children": (0, 10), "Babies": (0, 10),
          "PreviousCancellations": (0, 30), "PreviousBookingsNotCanceled": (0, 80)}
CATEGORIES = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
              "ReservedRoomType", "Agent", "Company", "CustomerType"]
DEFAULT_BOOKING = {
    "LeadTime": 60, "ArrivalDateYear": 2016, "ArrivalDateMonth": "August", "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 1, "StaysInWeekNights": 2, "Adults": 2, "Children": 0, "Babies": 0,
    "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A", "Agent": "9", "Company": NONE, "CustomerType": "Transient",
}


# ---------------------------------------------------------------- loading (cached)
def model_path(rel_path):
    """Where a saved model is. Regression models live in artifacts/regression/; the regression
    notebooks save their tuned models straight to artifacts/, so look there too."""
    path = ART / rel_path
    if not path.exists() and rel_path.startswith("regression/"):
        old = ART / Path(rel_path).name
        if old.exists():
            return old
    return path


@st.cache_resource(show_spinner="Loading saved model ...")
def load_model(rel_path):
    return joblib.load(model_path(rel_path))


@st.cache_data
def read_csv(path, **kw):
    return pd.read_csv(path, **kw)


@st.cache_data
def read_json(path):
    return json.loads(Path(path).read_text())


@st.cache_data
def load_split(name):
    """A prepared split (data/splits/<name>.csv) or None if `python main.py prepare` was not run."""
    try:
        from src.data.prepare import load_partition
        return load_partition(name)
    except (FileNotFoundError, OSError):
        return None


@st.cache_data
def category_options():
    """Dropdown choices for each category, most common first (from the TRAIN split only)."""
    train = load_split("train")
    opts = {}
    for c in CATEGORIES:
        if c == "ArrivalDateMonth":
            opts[c] = MONTHS
            continue
        values = train[c].dropna().astype(str).value_counts().index.tolist() if train is not None else []
        values = values or [DEFAULT_BOOKING[c]]
        if c in ("Agent", "Company", "Country"):
            values = [NONE] + values                     # these can be empty in the data
        opts[c] = values
    return opts


def exists(path):
    return Path(path).exists()


def show_table(path, cols=None, note=None, **kw):
    if not exists(path):
        st.info(f"`{Path(path).relative_to(ROOT)}` not found yet - run the training command first.")
        return None
    df = read_csv(path, **kw)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    st.dataframe(df.round(3), hide_index=True, **WIDE)
    if note:
        st.caption(note)
    return df


def show_image(path, caption=None):
    if exists(path):
        st.image(str(path), caption=caption, **WIDE)
    else:
        st.caption(f"(figure `{Path(path).name}` not found)")


# ---------------------------------------------------------------- booking form
def fill_booking(values, actual=None):
    for c, v in values.items():
        st.session_state[f"f_{c}"] = v
    st.session_state["actual"] = actual


def fill_random_booking():
    test = load_split("test")
    if test is None:
        return
    row = test.iloc[random.randrange(len(test))]
    opts = category_options()
    values = {}
    for c in SOURCE_FEATURES:
        v = row[c]
        if c in CATEGORIES:
            v = NONE if pd.isna(v) else str(v)
            if v not in opts[c]:                           # rare value not in the dropdown
                v = NONE if NONE in opts[c] else opts[c][0]
        else:
            v = 0 if pd.isna(v) else int(v)
            if c in RANGES:
                v = min(max(v, RANGES[c][0]), RANGES[c][1])
        values[c] = v
    fill_booking(values, actual={"row_id": int(row.name), "IsCanceled": row["IsCanceled"], "ADR": row["ADR"]})


def booking_form():
    """Widgets for the 20 booking-time inputs. Returns the booking as a one-row DataFrame."""
    if "f_LeadTime" not in st.session_state:
        fill_booking(DEFAULT_BOOKING)
    opts = category_options()
    for col in CATEGORIES:                       # keep every dropdown on a valid choice
        if st.session_state.get(f"f_{col}") not in opts[col]:
            st.session_state[f"f_{col}"] = opts[col][0]

    b1, b2, _ = st.columns([1.3, 1, 2])
    b1.button("🎲 Fill with a real test booking", on_click=fill_random_booking,
              disabled=load_split("test") is None,
              help="Picks a random booking from the held-out TEST split, so you can compare with the real outcome.")
    b2.button("↺ Reset", on_click=fill_booking, args=(DEFAULT_BOOKING,))

    num = lambda col, label, w: w.number_input(label, *RANGES[col], step=1, key=f"f_{col}")
    pick = lambda col, label, w: w.selectbox(label, opts[col], key=f"f_{col}")

    st.markdown("**When**")
    c = st.columns(4)
    num("LeadTime", "Lead time (days)", c[0])
    c[1].selectbox("Arrival year", [2015, 2016, 2017], key="f_ArrivalDateYear")
    pick("ArrivalDateMonth", "Arrival month", c[2])
    num("ArrivalDateDayOfMonth", "Arrival day", c[3])

    st.markdown("**Stay and guests**")
    c = st.columns(5)
    num("StaysInWeekendNights", "Weekend nights", c[0])
    num("StaysInWeekNights", "Week nights", c[1])
    num("Adults", "Adults", c[2])
    num("Children", "Children", c[3])
    num("Babies", "Babies", c[4])

    st.markdown("**Booking details**")
    c = st.columns(4)
    pick("Meal", "Meal", c[0])
    pick("ReservedRoomType", "Reserved room type", c[1])
    pick("MarketSegment", "Market segment", c[2])
    pick("DistributionChannel", "Distribution channel", c[3])
    c = st.columns(4)
    pick("CustomerType", "Customer type", c[0])
    pick("Country", "Country", c[1])
    pick("Agent", "Agent ID", c[2])
    pick("Company", "Company ID", c[3])

    st.markdown("**Guest history**")
    c = st.columns(3)
    c[0].selectbox("Repeated guest", [0, 1], format_func=lambda v: "Yes" if v else "No", key="f_IsRepeatedGuest")
    num("PreviousCancellations", "Previous cancellations", c[1])
    num("PreviousBookingsNotCanceled", "Previous bookings not cancelled", c[2])

    booking = {col: st.session_state[f"f_{col}"] for col in SOURCE_FEATURES}
    booking = {k: (np.nan if v == NONE else v) for k, v in booking.items()}
    frame = pd.DataFrame([booking])
    for col in CATEGORIES:                      # same types as the training data
        frame[col] = frame[col].astype("string")
    frame["Children"] = frame["Children"].astype(float)
    frame["Babies"] = frame["Babies"].astype(float)
    return task_data(frame, "clustering")[0]   # the 20 SOURCE_FEATURES, cleaned like training


def actual_outcome():
    a = st.session_state.get("actual")
    return a if a else None


# ---------------------------------------------------------------- clustering helpers
def segment_names(profile):
    """Names for clusters. k=3: the team's rule (same as src/inference/clustering.py).
    Other k (baselines): name each cluster by the feature that differs most from the average."""
    if len(profile) == 3:
        from src.inference.clustering import segment_names as team_names
        return team_names(profile)
    traits = {"lead_time": ("Early planners", "Last-minute bookers"), "nights": ("Long stays", "Short stays"),
              "adults": ("Groups", "Solo travellers"), "children": ("Families", None),
              "repeated_guest": ("Repeat guests", None), "has_company": ("Company bookings", None)}
    names = {}
    for c, row in profile.iterrows():
        best, label = 0, "Typical bookings"
        for col, (high, low) in traits.items():
            mean, std = profile[col].mean(), profile[col].std() or 1
            z = (row[col] - mean) / std
            if z > best and high:
                best, label = z, high
            if -z > best and low:
                best, label = -z, low
        names[c] = f"{label} (cluster {c})"
    return names


# ---------------------------------------------------------------- pages
def overview_page():
    st.header("🏨 City Hotel bookings (H2.csv)")
    st.write("Three tasks on the same cleaned data: **Regression** predicts the average daily rate (ADR), "
             "**Classification** predicts whether a booking is cancelled (IsCanceled), and **Clustering** "
             "finds customer segments. All of them use only the 20 columns known **at booking time**, "
             "so nothing from the future leaks into the models.")

    rep_path = OUT / "preparation" / "preparation_report.json"
    if exists(rep_path):
        rep = read_json(rep_path)
        c = st.columns(4)
        c[0].metric("Raw rows", f"{rep['input_rows']:,}")
        c[1].metric("Zero-guest rows removed", f"{rep['removed_known_zero_guest_rows']:,}")
        c[2].metric("Duplicates removed", f"{rep['removed_exact_duplicate_rows']:,}")
        c[3].metric("Rows kept", f"{rep['retained_rows']:,}")
        c = st.columns(4)
        for col, part in zip(c, ["train", "validation", "test"]):
            col.metric(f"{part.capitalize()} rows", f"{rep['actual_rows'][part]:,}")
        c[3].metric("Cancel rate (train)", f"{rep['training_cancel_rate']:.1%}")
        st.caption("Split: grouped 60 / 20 / 20, identical bookings always stay in the same split. "
                   f"Cleaning policy: {rep['policy']}")
    else:
        st.info("Run `python main.py prepare` to create the cleaned data and splits.")

    st.subheader("Saved models")
    rows = []
    for task, models in MODELS.items():
        for name, m in models.items():
            for version in ("baseline", "tuned"):
                if version in m:
                    shown = "final" if m["key"] == "linear_regression" else version
                    rows.append({"Task": task, "Model": name, "Version": shown,
                                 "Status": "✅ loaded" if model_path(m[version]).exists() else "❌ missing",
                                 "File": f"artifacts/{m[version]}", "How to create": m["cmd"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE)

    st.subheader("Exploratory analysis")
    eda = OUT / "eda"
    tab1, tab2 = st.tabs(["Figures", "Column overview"])
    with tab1:
        figs = sorted((eda / "figures").glob("*.png")) if exists(eda / "figures") else []
        if figs:
            pick = st.selectbox("Figure", figs, format_func=lambda p: p.stem.split("_", 1)[-1].replace("_", " ").capitalize())
            show_image(pick)
        else:
            st.info("Run `python main.py analyze` to create the EDA figures.")
    with tab2:
        show_table(eda / "tables" / "column_overview.csv")


def model_picker(task):
    models = MODELS[task]
    deployed = deployed_model(task)
    name = st.sidebar.selectbox("Model", list(models),
                                format_func=lambda n: f"{n}  ⭐ selected" if n == deployed else n)
    if "baseline" in models[name]:
        version = st.sidebar.radio("Version", ["tuned", "baseline"],
                                   format_func=lambda v: "Tuned (optimized)" if v == "tuned" else "Baseline (defaults)")
    else:
        version = "tuned"
        st.sidebar.radio("Version", ["Final model (no hyperparameters to tune)"], disabled=True)
        st.sidebar.caption("Linear Regression has no hyperparameters, so there is one model only.")
    return name, version, models[name]


def m_key(m):
    return m["key"]


def deployed_model(task):
    if task == "Classification" and exists(OUT / "tables" / "selection.json"):
        run = read_json(OUT / "tables" / "selection.json")["run"]
        for n, m in MODELS[task].items():
            if run.startswith(m["key"]):
                return n
    if task == "Regression":
        return "Random Forest"
    if task == "Clustering":
        return "K-Means"
    return None


def get_model(m, version):
    path = model_path(m[version])
    if not path.exists():
        st.warning(f"This model is not trained yet (`artifacts/{m[version]}` is missing).\n\n"
                   f"Create it with: `{m['cmd']}`")
        return None
    try:
        return load_model(m[version])
    except Exception as e:                      # e.g. saved with an older version of the code
        st.error(f"Could not load `artifacts/{m[version]}`: {e}\n\nRe-create it with: `{m['cmd']}`")
        return None


@st.cache_data(show_spinner="Scoring the clusters on the validation set ...")
def cluster_quality(rel_path, sample=5000):
    """Per-cluster silhouette and Davies-Bouldin on the validation set (Euclidean, in the model's
    preprocessed space - the same way src/clustering/experiment.py scores the models)."""
    from sklearn.metrics import silhouette_samples
    pipe = load_model(rel_path)
    X = task_data(load_split("validation"), "clustering")[0]
    Z = np.asarray(pipe[:-1].transform(X), dtype=float)
    labels = np.asarray(pipe[-1].predict(Z))
    idx = np.random.RandomState(42).choice(len(Z), min(sample, len(Z)), replace=False)
    Zs, ls = Z[idx], labels[idx]
    sil = silhouette_samples(Zs, ls)
    ks = np.unique(labels)
    centers = np.array([Z[labels == k].mean(axis=0) for k in ks])
    spread = np.array([np.linalg.norm(Z[labels == k] - c, axis=1).mean() for k, c in zip(ks, centers)])
    rows = {}
    for i, k in enumerate(ks):
        ratios = [(spread[i] + spread[j]) / np.linalg.norm(centers[i] - centers[j]) for j in range(len(ks)) if j != i]
        rows[int(k)] = {"silhouette": float(sil[ls == k].mean()) if (ls == k).any() else np.nan,
                        "davies_bouldin": float(max(ratios))}
    return pd.DataFrame.from_dict(rows, orient="index"), Zs, ls


def booking_silhouette(rel_path, X):
    """Silhouette of ONE booking: (b - a) / max(a, b), against the validation sample.
    a = mean distance to its own cluster, b = mean distance to the nearest other cluster."""
    pipe = load_model(rel_path)
    _, Zs, ls = cluster_quality(rel_path)
    z = np.asarray(pipe[:-1].transform(X), dtype=float)[0]
    own = int(pipe[-1].predict(z[None, :])[0])
    d = np.linalg.norm(Zs - z, axis=1)
    a = d[ls == own].mean()
    b = min(d[ls == k].mean() for k in np.unique(ls) if k != own)
    return float((b - a) / max(a, b))


def clustering_page(name, version, m):
    key = m["key"]
    tab_pred, tab_cmp, tab_tune, tab_fig = st.tabs(["Assign a booking", "Comparison", "Tuning", "Figures"])
    with tab_pred:
        X = booking_form()
        model = get_model(m, version)
        if model is not None and st.button("Find segment", type="primary"):
            cluster = int(model.predict(X)[0])
            prof_file = CL_TABLES / (f"{key}_profiles.csv" if version == "tuned" else f"{key}_baseline_profiles.csv")
            if exists(prof_file):
                profile = read_csv(prof_file, index_col="cluster")
                st.success(f"### Cluster {cluster}: {segment_names(profile).get(cluster, f'Cluster {cluster}')}")
                quality = None
                if load_split("validation") is not None:
                    quality, _, _ = cluster_quality(m[version])
                    profile = profile.join(quality)
                    c = st.columns(4)
                    c[0].metric("This booking's silhouette", f"{booking_silhouette(m[version], X):.3f}",
                                help="From -1 to 1. Near 1 = the booking sits deep inside its cluster; "
                                     "near 0 = it is on the border with another cluster.")
                    c[1].metric(f"Cluster {cluster} silhouette", f"{quality.loc[cluster, 'silhouette']:.3f}",
                                help="Average silhouette of the validation bookings in this cluster (higher is better).")
                    c[2].metric(f"Cluster {cluster} Davies–Bouldin", f"{quality.loc[cluster, 'davies_bouldin']:.3f}",
                                help="This cluster's worst ratio (spread of the two clusters / distance between "
                                     "their centers). Lower is better. The model's Davies–Bouldin is the average "
                                     "over all clusters.")
                    row = read_csv(CL_TABLES / "clustering_comparison.csv") if exists(CL_TABLES / "clustering_comparison.csv") else None
                    if row is not None:
                        row = row[(row["file"] == key) & (row["config"] == version)]
                    if row is not None and not row.empty:
                        c[3].metric("Whole model (sil / DB)",
                                    f"{row.iloc[0]['silhouette_val']:.3f} / {row.iloc[0]['davies_bouldin_val']:.3f}")
                st.write("What every cluster looks like on average (train + validation). "
                         "Your booking's cluster is highlighted:")
                st.dataframe(profile.style.apply(
                    lambda r: ["background-color: rgba(70,130,255,0.25)" if r.name == cluster else "" for _ in r],
                    axis=1).format(precision=2), **WIDE)
                st.caption("silhouette and davies_bouldin: scored per cluster on the validation set. "
                           "adr_after and cancel_rate_after are only used to DESCRIBE clusters after the model "
                           "was chosen - they were never used to pick the hyperparameters.")
            else:
                st.success(f"### Cluster {cluster}")
    with tab_cmp:
        st.subheader("All clustering models: baseline vs tuned (validation)")
        st.caption("Same table as `python -m src.clustering.compare_models`.")
        table = show_table(CL_TABLES / "clustering_comparison.csv",
                           note="Selection uses unsupervised criteria only: silhouette (higher is better), "
                                "Davies-Bouldin (lower is better), stability ARI when refitted on validation "
                                "(>= 0.90), smallest cluster >= 5%, k >= 3, and 10/10 row orders giving the same clusters.")
        if table is not None:
            tuned = table[table["config"] == "tuned"]
            stable = tuned[(tuned["stability_ari"] >= 0.90) & (tuned["shuffles_passed"] == 10)]
            best = (stable if not stable.empty else tuned).sort_values(
                ["silhouette_val", "davies_bouldin_val"], ascending=[False, True]).iloc[0]
            st.success(f"Best tuned model (must pass every shuffle, then validation silhouette): "
                       f"**{best['model']}, k={best['k']}** ({best['settings']})")

        st.subheader(f"{name}: what `python -m src.clustering.{key}_tuned` prints")
        st.markdown("**Baseline vs tuned**")
        show_table(CL_TABLES / f"{key}_baseline_vs_tuned.csv")
        summary_path = ART / "clustering" / f"{key}_summary.json"
        summary = read_json(summary_path) if exists(summary_path) else None
        if summary:
            st.caption(f"selection: {summary['selection_rule']['result']}")
        st.markdown("**Tuned cluster profiles**")
        show_table(CL_TABLES / f"{key}_profiles.csv")
        if summary and summary.get("cancellation_test"):
            t = summary["cancellation_test"]
            rates = ", ".join(f"cluster {c}: {r:.0%}" for c, r in t["cancel_rate_per_cluster"].items())
            st.info(f"Does cancellation differ between clusters? chi-square p-value = {t['chi2_p_value']:.2e} "
                    f"(**{'yes' if t['significant'] else 'no evidence'}**). Cancel rate per cluster: {rates}. "
                    "IsCanceled is used here only to describe the clusters, after the model was chosen.")
        st.markdown("**Baseline cluster profiles**")
        show_table(CL_TABLES / f"{key}_baseline_profiles.csv")
    with tab_tune:
        st.subheader(f"{name}: every setting tried")
        df = show_table(CL_TABLES / f"{key}_search.csv")
        if df is not None and "passes_rule" in df:
            st.caption(f"{len(df)} settings tried, {int(df['passes_rule'].sum())} pass the selection rule.")
        show_image(CL_FIGS / f"{key}_k_selection.png", "How the scores change with the number of clusters k")
    with tab_fig:
        show_image(CL_FIGS / f"{key}_pca.png", "Clusters drawn on the first two PCA components")
        if key == "agglomerative":
            show_image(CL_FIGS / "agglomerative_dendrogram.png", "Dendrogram")


def show_actual(task):
    a = actual_outcome()
    if not a:
        return
    if task == "Classification":
        st.caption(f"Real outcome of test booking #{a['row_id']}: "
                   f"**{'Cancelled' if int(a['IsCanceled']) == 1 else 'Not cancelled'}**")
    elif pd.notna(a["ADR"]):
        st.caption(f"Real ADR of test booking #{a['row_id']}: **{float(a['ADR']):.2f}**")


def classification_page(name, version, m):
    key = m["key"]
    threshold = read_json(OUT / "tables" / "selection.json").get("threshold", 0.5) \
        if exists(OUT / "tables" / "selection.json") else 0.5
    tab_pred, tab_cmp, tab_tune = st.tabs(["Predict cancellation", "Comparison", "Tuning"])
    with tab_pred:
        X = booking_form()
        model = get_model(m, version)
        if model is not None and st.button("Predict cancellation", type="primary"):
            if X[["Adults", "Children", "Babies"]].fillna(0).sum(axis=1).iloc[0] == 0:
                st.error("A booking needs at least one guest.")
            else:
                p = float(model.predict_proba(X)[:, 1][0])
                if p >= threshold:
                    st.error(f"### Likely to CANCEL  ({p:.0%} probability)")
                else:
                    st.success(f"### Likely to STAY  ({p:.0%} probability of cancelling)")
                st.progress(p)
                st.caption(f"Decision threshold: {threshold}")
                show_actual("Classification")
    with tab_cmp:
        if exists(OUT / "tables" / "selection.json"):
            sel = read_json(OUT / "tables" / "selection.json")
            st.info(f"Selected model: **{sel['run']}**. Criterion: {sel['criterion']} "
                    f"(validation AP = {sel['validation_ap']:.3f}).")
        cols = ["run", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        st.subheader("Validation")
        show_table(OUT / "tables" / "validation.csv", cols)
        st.subheader("Test (final check only)")
        show_table(OUT / "tables" / "test.csv", ["run", "selected"] + cols[1:])
        st.subheader("Original vs PCA vs LDA features (validation)")
        show_table(OUT / "tables" / "reduction.csv", ["model", "representation", "width"] + cols[1:])
        show_image(OUT / "figures" / "test_curves.png", "ROC and precision-recall curves (test)")
        show_image(OUT / "figures" / "test_matrices.png", "Confusion matrices (test)")
    with tab_tune:
        st.subheader(f"{name}: 3-fold training CV for every setting tried")
        path = OUT / "tables" / "training_cv.csv"
        if exists(path):
            df = read_csv(path)
            df = df[df["run"].str.startswith(key)].sort_values("mean_ap", ascending=False)
            st.dataframe(df, hide_index=True, **WIDE)
            st.caption("mean_ap = average precision (area under the precision-recall curve), averaged over folds.")
        else:
            st.info("Run `python -m src.classification.train` first.")


def regression_page(name, version, m):
    tab_pred, tab_cmp, tab_tune = st.tabs(["Predict ADR", "Comparison", "Tuning"])
    with tab_pred:
        X = booking_form()
        model = get_model(m, version)
        if model is not None and st.button("Predict ADR", type="primary"):
            adr = float(model.predict(X)[0])
            st.success(f"### Predicted ADR: {adr:.2f} per night")
            nights = int(X["StaysInWeekendNights"].iloc[0] + X["StaysInWeekNights"].iloc[0])
            if nights:
                st.caption(f"About {adr * nights:,.2f} for the {nights}-night stay.")
            show_actual("Regression")
    reg = OUT / "regression"
    with tab_cmp:
        st.info("Selected model: **Random Forest** (lowest validation error).")
        frames = []
        for f in ["linear_regression", "ridge", "xgboost"]:
            if exists(reg / f"{f}_metrics.csv"):
                frames.append(read_csv(reg / f"{f}_metrics.csv")[["Model", "Split", "MAE", "RMSE", "R2"]])
        if exists(reg / "random_forest" / "validation.csv"):
            rf = read_csv(reg / "random_forest" / "validation.csv")
            frames.append(pd.DataFrame({"Model": "Random Forest (" + rf["configuration"].str.capitalize() + ")",
                                        "Split": "Validation", "MAE": rf["MAE"], "RMSE": rf["RMSE"], "R2": rf["R2"]}))
        if exists(reg / "random_forest" / "test.json"):
            t = read_json(reg / "random_forest" / "test.json")
            frames.append(pd.DataFrame([{"Model": f"Random Forest ({t['selected'].capitalize()})", "Split": "Test",
                                         **t["test"]}])[["Model", "Split", "MAE", "RMSE", "R2"]])
        if frames:
            st.dataframe(pd.concat(frames, ignore_index=True).round(3), hide_index=True, **WIDE)
            st.caption("MAE / RMSE: average error in ADR units (lower is better). R2: share of the price "
                       "variation explained (higher is better).")
        else:
            st.info("No regression results yet.")
        st.subheader("Original features vs PCA")
        show_table(reg / "pca_comparison.csv")
        show_image(OUT / "figures" / "regression_pca_variance.png", "PCA explained variance")
    with tab_tune:
        if m["key"] == "random_forest":
            st.subheader("Random Forest: grouped CV for every setting tried")
            show_table(reg / "random_forest" / "search.csv")
        else:
            st.subheader(f"{name}: baseline vs tuned")
            show_table(reg / f"{m['key']}_metrics.csv")
            st.caption("The full tuning search for this model is in its notebook in src/regression/.")


# ---------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="Hotel Booking ML", page_icon="🏨", layout="wide")
    st.sidebar.title("🏨 Hotel Booking ML")
    st.sidebar.caption("CSE382 · City Hotel (H2.csv)")
    task = st.sidebar.radio("Task", list(TASK_LABELS), format_func=TASK_LABELS.get)

    if task == "Overview":
        overview_page()
        return
    name, version, m = model_picker(task)
    shown = "final" if m_key(m) == "linear_regression" else version
    st.header(f"{TASK_LABELS[task]} · {name} · {shown}")
    {"Clustering": clustering_page, "Classification": classification_page,
     "Regression": regression_page}[task](name, version, m)


if __name__ == "__main__":
    main()
