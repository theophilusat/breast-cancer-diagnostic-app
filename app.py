import io
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# PAGE CONFIGURATION & RED-AND-WHITE STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Breast Cancer Diagnostics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #ffffff;
        color: #1e293b;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .header-banner {
        background: linear-gradient(135deg, #b91c1c 0%, #dc2626 50%, #ef4444 100%);
        padding: 2.5rem 1.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 20px rgba(220, 38, 38, 0.25);
        margin-bottom: 2rem;
        text-align: center;
        color: #ffffff;
    }
    .header-title {
        color: #ffffff;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    .header-subtitle {
        color: #fef2f2;
        font-size: 1.05rem;
        font-weight: 500;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: #ffffff;
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 8px;
        color: #475569;
        font-weight: 600;
        border: none;
        padding: 0 20px;
        transition: all 0.2s ease-in-out;
    }
    .stTabs [aria-selected="true"] {
        background-color: #dc2626 !important;
        color: #ffffff !important;
        box-shadow: 0 4px 10px rgba(220, 38, 38, 0.3);
    }
    div[data-testid="stForm"] {
        background-color: #ffffff;
        color: #1e293b;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    .diagnostic-card-benign {
        background: #ffffff;
        border: 2px solid #94a3b8;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .diagnostic-card-malignant {
        background: #fef2f2;
        border: 2px solid #dc2626;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(220, 38, 38, 0.15);
    }
    .metric-title {
        color: #64748b;
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .metric-value-benign {
        color: #334155;
        font-size: 2rem;
        font-weight: 800;
    }
    .metric-value-malignant {
        color: #dc2626;
        font-size: 2rem;
        font-weight: 800;
    }
    div[data-testid="stFileUploader"] {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 1.5rem;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #dc2626;
    }
    .stButton > button {
        background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%);
        color: #ffffff;
        font-weight: 600;
        font-size: 1rem;
        border-radius: 10px;
        border: none;
        padding: 0.75rem 1.5rem;
        box-shadow: 0 4px 10px rgba(220, 38, 38, 0.25);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #b91c1c 0%, #991b1b 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(220, 38, 38, 0.4);
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# HEADER DISPLAY
# ---------------------------------------------------------
st.markdown(
    """
<div class="header-banner">
    <div class="header-title">🩺 Breast Cancer Diagnostic Platform</div>
    <div class="header-subtitle">Machine Learning Predictive Engine & Image Analytics</div>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = joblib.load("breast_cancer_model.pkl")
    try:
        scaler = joblib.load("scaler.pkl")
    except Exception:
        scaler = None
    feature_cols = list(joblib.load("feature_columns.pkl"))
    return model, scaler, feature_cols


try:
    default_model, default_scaler, feature_cols = load_assets()
except Exception:
    default_model, default_scaler, feature_cols = None, None, []

# Application Navigation Tabs
tab1, tab2, tab3 = st.tabs(
    [
        "📋 Testing the model",
        "📁 Training of the model",
        "🖼️ Mammography Visual AI",
    ]
)

plt.style.use("default")
plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "grid.color": "#f1f5f9",
        "text.color": "#1e293b",
        "axes.labelcolor": "#374151",
        "xtick.color": "#4b5563",
        "ytick.color": "#4b5563",
        "font.family": "sans-serif",
    }
)


def prepare_single_patient_df(
    age: int,
    tumor_size: float,
    inv_nodes: int,
    metastasis: int,
    history: int,
    menopause: int,
    breast_side: str,
    quadrant: str,
    expected_cols: list,
) -> pd.DataFrame:
    base = {
        "Age": float(age),
        "Tumor Size (cm)": float(tumor_size),
        "Inv-Nodes": float(inv_nodes),
        "Metastasis": float(metastasis),
        "History": float(history),
        "Menopause": float(menopause),
        f"Breast_{breast_side}": 1.0,
        f"Breast Quadrant_{quadrant}": 1.0,
    }
    row = {col: 0.0 for col in expected_cols}
    for col in expected_cols:
        if col in base:
            row[col] = base[col]
        elif col.startswith("Breast_"):
            side = col.replace("Breast_", "", 1).strip().lower()
            row[col] = 1.0 if breast_side.lower() == side else 0.0
        elif col.startswith("Breast Quadrant_"):
            quad = col.replace("Breast Quadrant_", "", 1).strip().lower()
            row[col] = 1.0 if quadrant.lower() == quad else 0.0
    return pd.DataFrame([row], columns=expected_cols)


def predict_with_artifact(model, scaler, df_input: pd.DataFrame):
    candidates = [df_input.to_numpy(dtype=float), df_input]
    if scaler is not None:
        try:
            scaled_arr = scaler.transform(df_input)
            candidates.insert(0, scaled_arr)
        except Exception:
            pass

    last_err = None
    for payload in candidates:
        try:
            pred = model.predict(payload)[0]
            proba = (
                model.predict_proba(payload)[0]
                if hasattr(model, "predict_proba")
                else None
            )
            return pred, proba, None
        except Exception as exc:
            last_err = exc
    return None, None, last_err


# =========================================================
# TAB 1: TESTING THE MODEL
# =========================================================
with tab1:
    st.markdown("### 👤 Clinical Feature Input")
    st.write(
        "Fill out the clinical parameters below to generate a single diagnostic prediction."
    )
    with st.form("patient_data_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            tumor_size = st.number_input(
                "Tumor Size (cm)",
                min_value=0.0,
                max_value=20.0,
                value=2.5,
                step=0.1,
            )
            inv_nodes = st.number_input(
                "Involved Lymph Nodes", min_value=0, max_value=50, value=0
            )
            metastasis = st.selectbox(
                "Metastasis Status",
                options=[0, 1],
                format_func=lambda x: "Present (1)" if x == 1 else "Absent (0)",
            )
        with col2:
            history = st.selectbox(
                "Family History",
                options=[0, 1],
                format_func=lambda x: "Positive (1)" if x == 1 else "Negative (0)",
            )
            menopause = st.selectbox(
                "Menopause Status",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )
            breast_side = st.selectbox("Breast Anatomy", options=["Left", "Right"])
            quadrant = st.selectbox(
                "Anatomical Quadrant",
                options=[
                    "Upper outer",
                    "Upper inner",
                    "Lower outer",
                    "Lower inner",
                ],
            )

        submit_button = st.form_submit_button(label="⚡ Run Diagnostic Analysis")

    if submit_button:
        if default_model is None or not feature_cols:
            st.error(
                "Pre-trained model artifacts (`breast_cancer_model.pkl`, `feature_columns.pkl`) were not found. "
                "Place them in the app directory or use Tab 2 to train and benchmark on a CSV dataset."
            )
        else:
            df_input = prepare_single_patient_df(
                age=age,
                tumor_size=tumor_size,
                inv_nodes=inv_nodes,
                metastasis=metastasis,
                history=history,
                menopause=menopause,
                breast_side=breast_side,
                quadrant=quadrant,
                expected_cols=feature_cols,
            )
            prediction, probabilities, pred_err = predict_with_artifact(
                default_model, default_scaler, df_input
            )
            if pred_err is not None:
                st.error(f"Model inference failed: {pred_err}")
            else:
                st.markdown("---")
                st.markdown("### 📊 Diagnostic Output")
                m_col1, m_col2 = st.columns(2)
                is_malignant = int(prediction) == 1
                card_class = (
                    "diagnostic-card-malignant"
                    if is_malignant
                    else "diagnostic-card-benign"
                )
                val_class = (
                    "metric-value-malignant"
                    if is_malignant
                    else "metric-value-benign"
                )
                result_text = "MALIGNANT" if is_malignant else "BENIGN"
                confidence_pct = (
                    f"{float(np.max(probabilities)) * 100:.1f}%"
                    if probabilities is not None
                    else "N/A"
                )

                with m_col1:
                    st.markdown(
                        f"""
<div class="{card_class}">
    <div class="metric-title">Predicted Diagnosis</div>
    <div class="{val_class}">{result_text}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
                with m_col2:
                    st.markdown(
                        f"""
<div class="{card_class}">
    <div class="metric-title">Confidence Score</div>
    <div class="{val_class}">{confidence_pct}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                st.write("")
                if probabilities is not None and len(probabilities) >= 2:
                    res_col1, res_col2 = st.columns(2)
                    res_col1.metric(
                        "Benign Probability", f"{probabilities[0] * 100:.1f}%"
                    )
                    res_col2.metric(
                        "Malignant Probability", f"{probabilities[1] * 100:.1f}%"
                    )

# =========================================================
# TAB 2: BATCH DATASET PREDICTION & MODEL COMPARISON
# =========================================================
with tab2:
    st.markdown("### 📁 Clinical Dataset Benchmark")
    st.write(
        "Upload a validated breast cancer clinical dataset (.CSV) to make bulk predictions, generate charts, and identify the best-fitted model."
    )
    uploaded_file = st.file_uploader(
        "Upload Breast Cancer Dataset (.CSV)", type=["csv"]
    )

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            if raw_df.empty:
                st.error("Uploaded CSV is empty.")
                st.stop()

            breast_cancer_keywords = [
                "tumor",
                "radius",
                "texture",
                "perimeter",
                "smoothness",
                "inv-nodes",
                "metastasis",
                "breast",
                "malignant",
                "benign",
                "mean",
                "area",
                "concavity",
                "symmetry",
            ]
            columns_lower = [str(c).lower() for c in raw_df.columns]
            keyword_matches = sum(
                any(kw in col for col in columns_lower)
                for kw in breast_cancer_keywords
            )

            if keyword_matches < 2:
                st.error(
                    "❌ **Invalid Dataset Error:** This application is restricted to **Breast Cancer datasets only**. "
                    "Please upload a CSV containing recognized clinical or diagnostic attributes."
                )
                st.stop()

            st.success("✅ Valid Breast Cancer Dataset Verified Successfully!")
            st.write("### Dataset Preview:")
            st.dataframe(raw_df.head(), width="stretch")

            proc_df = raw_df.copy()
            proc_df.columns = [str(c).strip() for c in proc_df.columns]

            potential_targets = [
                c
                for c in proc_df.columns
                if c.lower()
                in [
                    "diagnosis result",
                    "diagnosis",
                    "target",
                    "class",
                    "label",
                    "outcome",
                    "status",
                ]
            ]
            default_target_idx = (
                proc_df.columns.get_loc(potential_targets[0])
                if potential_targets
                else len(proc_df.columns) - 1
            )
            target_col = st.selectbox(
                "🎯 Select the Target Column (Diagnosis/Class Label):",
                options=list(proc_df.columns),
                index=int(default_target_idx),
            )

            if st.button("🚀 Run Comprehensive ML Analysis & Visualizations"):
                with st.spinner(
                    "Processing dataset, training ML models, and generating diagnostic charts..."
                ):
                    id_like_cols = [
                        c
                        for c in proc_df.columns
                        if c.lower()
                        in ["s/n", "id", "patient_id", "patient id", "year"]
                    ]
                    proc_df = proc_df.drop(columns=id_like_cols, errors="ignore")

                    valid_target_mask = proc_df[target_col].notna()
                    proc_df = proc_df.loc[valid_target_mask].copy()

                    le = LabelEncoder()
                    y = le.fit_transform(
                        proc_df[target_col].astype(str).str.strip()
                    )
                    unique_classes = np.unique(y)

                    if len(unique_classes) < 2:
                        st.error(
                            f"⚠️ Target column '{target_col}' contains only {len(unique_classes)} class."
                        )
                        st.stop()

                    X_raw = proc_df.drop(columns=[target_col])
                    X_df = pd.get_dummies(X_raw, drop_first=True, dtype=float)
                    for col in X_df.columns:
                        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")

                    # Drop columns that are completely NaN or constant
                    X_df = X_df.dropna(axis=1, how="all")
                    X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0.0)
                    X_df = X_df.loc[:, X_df.nunique() > 1]

                    if X_df.shape[1] == 0:
                        st.error(
                            "No usable numeric/categorical features remained after cleaning."
                        )
                        st.stop()

                    target_key = "__target_encoded__"
                    corr_df = X_df.copy()
                    corr_df[target_key] = y

                    # 1. FEATURE CORRELATION MATRIX
                    st.markdown("---")
                    st.header(
                        "📊 Feature Correlation Matrix (Top Correlated Features)"
                    )
                    n_features_to_show = min(12, len(corr_df.columns))
                    corr_series = (
                        corr_df.corr()[target_key]
                        .drop(labels=[target_key], errors="ignore")
                        .abs()
                        .dropna()
                        .sort_values(ascending=False)
                    )
                    top_corr_features = [target_key] + corr_series.head(
                        max(1, n_features_to_show - 1)
                    ).index.tolist()
                    filtered_corr_df = corr_df[top_corr_features].rename(
                        columns={target_key: target_col}
                    )

                    fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
                    sns.heatmap(
                        filtered_corr_df.corr(),
                        annot=True,
                        fmt=".2f",
                        cmap="coolwarm",
                        vmin=-1.0,
                        vmax=1.0,
                        linewidths=0.5,
                        ax=ax_corr,
                    )
                    ax_corr.set_title(
                        "Top Correlated Features Matrix", fontsize=14, pad=12
                    )
                    plt.xticks(rotation=90)
                    plt.yticks(rotation=0)
                    st.pyplot(fig_corr)
                    plt.close(fig_corr)

                    # 2. FEATURE DISTRIBUTIONS BY DIAGNOSIS
                    st.markdown("---")
                    st.header("📦 Feature Distributions by Diagnosis")
                    plot_features = [
                        c for c in X_df.columns if c != target_col
                    ][:12]
                    if plot_features:
                        cols_per_row = 3
                        rows = (
                            len(plot_features) + cols_per_row - 1
                        ) // cols_per_row
                        fig_box, axes_box = plt.subplots(
                            rows, cols_per_row, figsize=(16, rows * 3.5)
                        )
                        axes_flat = np.array(axes_box).reshape(-1)
                        box_df = X_df[plot_features].copy()
                        box_df["Diagnosis_Label"] = le.inverse_transform(y)
                        palette_colors = sns.color_palette(
                            ["#3e647d", "#41ab79"],
                            n_colors=len(unique_classes),
                        )

                        for idx, feat in enumerate(plot_features):
                            sns.boxplot(
                                data=box_df,
                                x="Diagnosis_Label",
                                y=feat,
                                hue="Diagnosis_Label",
                                legend=False,
                                palette=palette_colors,
                                ax=axes_flat[idx],
                            )
                            axes_flat[idx].set_title(
                                f"Distribution of {feat}", fontsize=10
                            )
                            axes_flat[idx].set_xlabel("Diagnosis")

                        for j in range(len(plot_features), len(axes_flat)):
                            fig_box.delaxes(axes_flat[j])

                        plt.tight_layout()
                        st.pyplot(fig_box)
                        plt.close(fig_box)

                    # 3. PAIR PLOT
                    st.markdown("---")
                    st.header("📈 Pair Plot of Highly Correlated Features")
                    top_features = corr_series.head(5).index.tolist()
                    if len(top_features) >= 2:
                        try:
                            pair_df = X_df[top_features].copy()
                            pair_df["Diagnosis"] = le.inverse_transform(y)
                            pair_grid = sns.pairplot(
                                pair_df,
                                hue="Diagnosis",
                                palette="coolwarm",
                                diag_kind="kde",
                            )
                            pair_grid.figure.suptitle(
                                "Pair Plot of Highly Correlated Features",
                                y=1.02,
                            )
                            st.pyplot(pair_grid.figure)
                            plt.close(pair_grid.figure)
                        except Exception as pair_err:
                            st.info(f"Pair plot skipped: {pair_err}")

                    # 4. TRAIN AND EVALUATE ML MODELS
                    X = X_df.to_numpy(dtype=float)
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42,
                            stratify=y,
                        )
                    except ValueError:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )

                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)

                    models = {
                        "Logistic Regression": (
                            LogisticRegression(max_iter=1000, random_state=42),
                            True,
                        ),
                        "Decision Tree": (
                            DecisionTreeClassifier(random_state=42),
                            False,
                        ),
                        "Random Forest": (
                            RandomForestClassifier(
                                n_estimators=100, random_state=42
                            ),
                            False,
                        ),
                        "Support Vector Machine": (
                            SVC(probability=True, random_state=42),
                            True,
                        ),
                        "K-Nearest Neighbors": (
                            KNeighborsClassifier(),
                            True,
                        ),
                    }

                    results_list = []
                    st.markdown("---")
                    st.header("🔍 Individual Model Performance Diagnostics")

                    for m_name, (m_obj, use_scaled) in models.items():
                        X_tr = X_train_scaled if use_scaled else X_train
                        X_te = X_test_scaled if use_scaled else X_test

                        m_obj.fit(X_tr, y_train)
                        y_pred = m_obj.predict(X_te)
                        y_proba = (
                            m_obj.predict_proba(X_te)
                            if hasattr(m_obj, "predict_proba")
                            else None
                        )

                        acc = accuracy_score(y_test, y_pred)
                        prec = precision_score(
                            y_test,
                            y_pred,
                            average="weighted",
                            zero_division=0,
                        )
                        rec = recall_score(
                            y_test,
                            y_pred,
                            average="weighted",
                            zero_division=0,
                        )
                        f1 = f1_score(
                            y_test,
                            y_pred,
                            average="weighted",
                            zero_division=0,
                        )

                        roc_auc = np.nan
                        if y_proba is not None and len(np.unique(y_test)) >= 2:
                            try:
                                if len(unique_classes) == 2:
                                    roc_auc = roc_auc_score(
                                        y_test, y_proba[:, 1]
                                    )
                                else:
                                    roc_auc = roc_auc_score(
                                        y_test,
                                        y_proba,
                                        multi_class="ovr",
                                        average="weighted",
                                    )
                            except Exception:
                                roc_auc = np.nan

                        results_list.append(
                            {
                                "Model": m_name,
                                "Accuracy": acc,
                                "Precision": prec,
                                "Recall": rec,
                                "F1-Score": f1,
                                "ROC-AUC": roc_auc,
                            }
                        )

                        st.subheader(f"Model: {m_name}")
