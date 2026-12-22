import io
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as npimport io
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
    .stButton>button {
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
    .stButton>button:hover {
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
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, scaler, feature_cols


try:
    default_model, default_scaler, feature_cols = load_assets()
except Exception:
    default_model, default_scaler, feature_cols = None, None, []

# Application Navigation Tabs
tab1, tab2, = st.tabs(
    [
        "📋 Testing the model",
        "📁 Training of the model",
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

# =========================================================
# TAB 1: SINGLE PATIENT DIAGNOSTIC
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
                format_func=lambda x: (
                    "Present (1)" if x == 1 else "Absent (0)"
                ),
            )

        with col2:
            history = st.selectbox(
                "Family History",
                options=[0, 1],
                format_func=lambda x: (
                    "Positive (1)" if x == 1 else "Negative (0)"
                ),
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

        submit_button = st.form_submit_button(
            label="⚡ Run Diagnostic Analysis"
        )

    if submit_button:
        if default_model is None or not feature_cols:
            st.error(
                "Pre-trained model artifacts not found. Please upload a dataset in Tab 2 to run evaluations."
            )
        else:
            input_dict = {
                "Age": [age],
                "Tumor Size (cm)": [tumor_size],
                "Inv-Nodes": [inv_nodes],
                "Metastasis": [metastasis],
                "History": [history],
                "Menopause": [menopause],
            }
            df_input = pd.DataFrame(input_dict)

            for col in feature_cols:
                if "Breast_" in col:
                    side = col.replace("Breast_", "").strip()
                    df_input[col] = 1 if breast_side == side else 0
                elif "Breast Quadrant_" in col:
                    quad = col.replace("Breast Quadrant_", "").strip()
                    df_input[col] = 1 if quadrant == quad else 0

            for col in feature_cols:
                if col not in df_input.columns:
                    df_input[col] = 0

            df_input = df_input[feature_cols]
            prediction = default_model.predict(df_input)[0]
            probabilities = default_model.predict_proba(df_input)[0]

            st.markdown("---")
            st.markdown("### 📊 Diagnostic Output")

            m_col1, m_col2 = st.columns(2)
            card_class = (
                "diagnostic-card-malignant"
                if prediction == 1
                else "diagnostic-card-benign"
            )
            val_class = (
                "metric-value-malignant"
                if prediction == 1
                else "metric-value-benign"
            )
            result_text = "MALIGNANT" if prediction == 1 else "BENIGN"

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
                        <div class="{val_class}">{max(probabilities)*100:.1f}%</div>
                    </div>
                """,
                    unsafe_allow_html=True,
                )

            st.write("")
            res_col1, res_col2 = st.columns(2)
            res_col1.metric("Benign Probability", f"{probabilities[0]*100:.1f}%")
            res_col2.metric(
                "Malignant Probability", f"{probabilities[1]*100:.1f}%"
            )

            prob_mean = float(np.mean(probabilities)) * 100
            prob_sd = float(np.std(probabilities, ddof=1)) * 100
            st.caption(
                f"Output Probability Summary — Mean: {prob_mean:.1f}% | SD: {prob_sd:.1f}%"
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

            # ---------------------------------------------------------
            # STRICT BREAST CANCER DATASET VALIDATION CHECK
            # ---------------------------------------------------------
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

            # Check how many standard breast cancer feature keywords are present
            keyword_matches = sum(
                any(kw in col for col in columns_lower)
                for kw in breast_cancer_keywords
            )

            # Require at least 2 matching breast cancer indicators to pass
            if keyword_matches < 2:
                st.error(
                    "❌ **Invalid Dataset Error:** This application is strictly restricted to **Breast Cancer datasets only**. "
                    "The uploaded file does not contain recognized breast cancer attributes (such as tumor size, radius, texture, inv-nodes, etc.). "
                    "Please upload a valid breast cancer clinical or diagnostic dataset."
                )
                st.stop()

            st.success("✅ Valid Breast Cancer Dataset Verified Successfully!")
            st.write("### Dataset Preview:")
            st.dataframe(raw_df.head())

            # ---------------------------------------------------------
            # GENERALIZED PREPROCESSING & TARGET SELECTION
            # ---------------------------------------------------------
            proc_df = raw_df.copy()
            proc_df.columns = proc_df.columns.str.strip()

            # Identify candidate target columns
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
                options=proc_df.columns,
                index=int(default_target_idx),
            )

            if st.button("🚀 Run Comprehensive ML Analysis & Visualizations"):
                with st.spinner(
                    "Processing dataset, training ML models, and generating diagnostic charts..."
                ):
                    # Drop irrelevant IDs/Metadata dynamically
                    id_like_cols = [
                        c
                        for c in proc_df.columns
                        if c.lower()
                        in ["s/n", "id", "patient_id", "patient id", "year"]
                    ]
                    proc_df = proc_df.drop(
                        columns=id_like_cols, errors="ignore"
                    )

                    # Encode Target Variable securely
                    y_raw = proc_df[target_col].dropna()
                    proc_df = proc_df.loc[y_raw.index]

                    le = LabelEncoder()
                    y = le.fit_transform(
                        proc_df[target_col].astype(str).str.strip()
                    )
                    unique_classes = np.unique(y)

                    if len(unique_classes) < 2:
                        st.error(
                            f"⚠️ Target column '{target_col}' contains only {len(unique_classes)} class. Classification requires at least 2 distinct classes."
                        )
                        st.stop()

                    # Extract Feature Matrix (X) & Encode Categorical Variables
                    X_df = proc_df.drop(columns=[target_col])

                    # Convert all object/string columns into numerical dummies
                    X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)

                    # Impute missing values
                    X_df = X_df.apply(pd.to_numeric, errors="coerce").fillna(
                        X_df.mean()
                    )
                    X_df = X_df.fillna(0)

                    # Unified Numerical DataFrame for Analysis
                    corr_df = X_df.copy()
                    corr_df[target_col] = y

                    # ---------------------------------------------------------
                    # 1. FEATURE CORRELATION MATRIX (Top Correlated Features)
                    # ---------------------------------------------------------
                    st.markdown("---")
                    st.header(
                        "📊 Feature Correlation Matrix (Top Correlated Features)"
                    )

                    n_features_to_show = min(12, len(corr_df.columns))
                    top_corr_features = (
                        corr_df.corr()[target_col]
                        .abs()
                        .sort_values(ascending=False)
                        .head(n_features_to_show)
                        .index
                    )
                    filtered_corr_df = corr_df[top_corr_features]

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

                    # ---------------------------------------------------------
                    # 2. FEATURE DISTRIBUTIONS BY DIAGNOSIS (BOX PLOTS)
                    # ---------------------------------------------------------
                    st.markdown("---")
                    st.header("📦 Feature Distributions by Diagnosis")

                    plot_features = [
                        col for col in corr_df.columns if col != target_col
                    ][:12]
                    num_plots = len(plot_features)

                    if num_plots > 0:
                        cols_per_row = 3
                        rows = (num_plots + cols_per_row - 1) // cols_per_row

                        fig_box, axes_box = plt.subplots(
                            rows, cols_per_row, figsize=(16, rows * 3.5)
                        )
                        axes_box = (
                            axes_box.flatten()
                            if num_plots > 1
                            else [axes_box]
                        )

                        box_df = corr_df.copy()
                        box_df["Diagnosis_Label"] = le.inverse_transform(
                            box_df[target_col]
                        )

                        box_palette = (
                            ["#3e647d", "#41ab79"]
                            if len(le.classes_) == 2
                            else sns.color_palette(
                                "Set2", len(le.classes_)
                            )
                        )

                        for idx, feat in enumerate(plot_features):
                            sns.boxplot(
                                data=box_df,
                                x="Diagnosis_Label",
                                y=feat,
                                palette=box_palette,
                                ax=axes_box[idx],
                            )
                            axes_box[idx].set_title(
                                f"Distribution of {feat} by Target",
                                fontsize=10,
                            )
                            axes_box[idx].set_xlabel("Diagnosis")
                            axes_box[idx].set_ylabel(feat)

                        for j in range(idx + 1, len(axes_box)):
                            fig_box.delaxes(axes_box[j])

                        plt.tight_layout()
                        st.pyplot(fig_box)
                        plt.close(fig_box)

                    # ---------------------------------------------------------
                    # 3. PAIR PLOT OF HIGHLY CORRELATED FEATURES
                    # ---------------------------------------------------------
                    st.markdown("---")
                    st.header("📈 Pair Plot of Highly Correlated Features")

                    corrs = (
                        corr_df.corr()[target_col]
                        .abs()
                        .sort_values(ascending=False)
                    )
                    top_features = corrs.index[
                        1 : min(6, len(corrs))
                    ].tolist()

                    if len(top_features) >= 2:
                        pair_df = corr_df[top_features + [target_col]].copy()
                        pair_fig = sns.pairplot(
                            pair_df,
                            hue=target_col,
                            palette="coolwarm",
                            diag_kind="kde",
                        )
                        pair_fig.fig.suptitle(
                            "Pair Plot of Highly Correlated Features by Target Label",
                            y=1.02,
                        )
                        st.pyplot(pair_fig)
                        plt.close(pair_fig.fig)

                    # ---------------------------------------------------------
                    # 4. TRAIN AND EVALUATE ML MODELS
                    # ---------------------------------------------------------
                    X = X_df.values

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
                            LogisticRegression(
                                max_iter=1000, random_state=42
                            ),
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
                    st.header(
                        "🔍 Individual Model Performance Diagnostics (Confusion Matrices & ROC Curves)"
                    )

                    cm_mode = st.radio(
                        "Confusion Matrix Display Mode",
                        options=[
                            "Counts + Row % (Recall)",
                            "Raw Counts Only",
                            "Normalized by True Class (%)",
                            "Normalized Overall (%)",
                        ],
                        horizontal=True,
                    )

                    class_labels = [str(c) for c in le.classes_]

                    for m_name, (m_obj, use_scaled) in models.items():
                        X_tr = X_train_scaled if use_scaled else X_train
                        X_te = X_test_scaled if use_scaled else X_test

                        m_obj.fit(X_tr, y_train)
                        y_pred = m_obj.predict(X_te)

                        if hasattr(m_obj, "predict_proba"):
                            y_proba = m_obj.predict_proba(X_te)
                        else:
                            y_proba = None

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

                        # Generic ROC-AUC Calculation
                        roc_auc = np.nan
                        if y_proba is not None:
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

                        cm = confusion_matrix(y_test, y_pred)
                        row_dict = {
                            "Model": m_name,
                            "Accuracy": acc,
                            "Precision": prec,
                            "Recall": rec,
                            "F1-Score": f1,
                            "ROC-AUC": roc_auc,
                        }

                        if cm.shape == (2, 2):
                            tn, fp, fn, tp = cm.ravel()
                            row_dict.update(
                                {
                                    "TN": int(tn),
                                    "FP": int(fp),
                                    "FN": int(fn),
                                    "TP": int(tp),
                                }
                            )

                        results_list.append(row_dict)

                        st.subheader(f"Model: {m_name}")
                        col_cm, col_roc = st.columns(2)

                        with col_cm:
                            cm_row_pct = (
                                cm
                                / np.maximum(
                                    cm.sum(axis=1, keepdims=True), 1
                                )
                            ) * 100
                            cm_all_pct = cm / max(cm.sum(), 1) * 100

                            if cm_mode == "Raw Counts Only":
                                heat_data = cm
                                fmt = "d"
                                annot_data = True
                                cbar_label = "Count"
                                cmap_name = "coolwarm"
                            elif cm_mode == "Normalized by True Class (%)":
                                heat_data = cm_row_pct
                                fmt = ".1f"
                                annot_data = True
                                cbar_label = "Row %"
                                cmap_name = "Reds"
                            elif cm_mode == "Normalized Overall (%)":
                                heat_data = cm_all_pct
                                fmt = ".1f"
                                annot_data = True
                                cbar_label = "Overall %"
                                cmap_name = "Reds"
                            else:  # Counts + Row % (Recall)
                                heat_data = cm_row_pct
                                fmt = ""
                                cbar_label = "Row %"
                                cmap_name = "Reds"
                                role_tags = (
                                    np.array([["TN", "FP"], ["FN", "TP"]])
                                    if cm.shape == (2, 2)
                                    else None
                                )
                                annot_data = np.empty_like(cm, dtype=object)
                                for r in range(cm.shape[0]):
                                    for c in range(cm.shape[1]):
                                        tag = (
                                            f"\n({role_tags[r, c]})"
                                            if role_tags is not None
                                            else ""
                                        )
                                        annot_data[r, c] = (
                                            f"{cm[r, c]}\n{cm_row_pct[r, c]:.1f}%{tag}"
                                        )

                            fig_cm, ax_cm = plt.subplots(figsize=(5.6, 4.4))
                            sns.heatmap(
                                heat_data,
                                annot=annot_data,
                                fmt=fmt,
                                cmap=cmap_name,
                                xticklabels=class_labels,
                                yticklabels=class_labels,
                                cbar_kws={"label": cbar_label},
                                linewidths=0.8,
                                linecolor="#ffffff",
                                ax=ax_cm,
                            )
                            ax_cm.set_title(
                                f"Confusion Matrix — {m_name}",
                                fontsize=11,
                                pad=10,
                            )
                            ax_cm.set_xlabel("Predicted Diagnosis")
                            ax_cm.set_ylabel("Actual Diagnosis")
                            st.pyplot(fig_cm)

                            buf_cm = io.BytesIO()
                            fig_cm.savefig(
                                buf_cm,
                                format="png",
                                dpi=300,
                                bbox_inches="tight",
                            )
                            buf_cm.seek(0)
                            plt.close(fig_cm)

                            if cm.shape == (2, 2):
                                tn, fp, fn, tp = cm.ravel()
                                sensitivity = (
                                    tp / (tp + fn) if (tp + fn) else 0.0
                                )
                                specificity = (
                                    tn / (tn + fp) if (tn + fp) else 0.0
                                )
                                st.caption(
                                    f"TP: {tp} | TN: {tn} | **FN (Missed): {fn}** | FP: {fp} "
                                    f"— Sensitivity: {sensitivity:.1%}, Specificity: {specificity:.1%}"
                                )

                    if results_list:
                        results_df = pd.DataFrame(results_list)
                        metric_cols = [
                            c
                            for c in [
                                "Accuracy",
                                "Precision",
                                "Recall",
                                "F1-Score",
                                "ROC-AUC",
                            ]
                            if c in results_df.columns
                        ]
                        summary_stats_df = pd.DataFrame(
                            {
                                "Mean": results_df[metric_cols].mean(),
                                "SD": results_df[metric_cols].std(ddof=1),
                            }
                        )
                        st.markdown("---")
                        st.subheader(
                            "📐 Model Output Metrics Summary (Mean & SD)"
                        )
                        st.dataframe(summary_stats_df, use_container_width=True)
import pandas as pd
import seaborn as sns
import streamlit as st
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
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
    .stButton>button {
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
    .stButton>button:hover {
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
        <div class="header-subtitle">Machine Learning Predictive Engine &amp; Analytics</div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = joblib.load("breast_cancer_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, scaler, feature_cols


try:
    default_model, default_scaler, feature_cols = load_assets()
    artifact_error = None
except Exception as exc:
    default_model, default_scaler, feature_cols = None, None, []
    artifact_error = str(exc)

tab1, tab2 = st.tabs(
    [
        "📋 Testing the model",
        "📁 Training of the model",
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

# =========================================================
# TAB 1: SINGLE PATIENT DIAGNOSTIC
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
        if default_model is None or default_scaler is None or not feature_cols:
            st.error(
                "Pre-trained model artifacts not found. Please verify `breast_cancer_model.pkl`, `scaler.pkl`, and `feature_columns.pkl` or upload a dataset in Tab 2."
            )
            if artifact_error:
                st.caption(f"Load error: {artifact_error}")
        else:
            input_data = {
                "Age": age,
                "Tumor Size (cm)": tumor_size,
                "Inv-Nodes": inv_nodes,
                "Metastasis": metastasis,
                "History": history,
                "Menopause": menopause,
            }

            for col in feature_cols:
                if col in input_data:
                    continue
                if "Breast_" in col:
                    side = col.replace("Breast_", "").strip()
                    input_data[col] = 1 if breast_side == side else 0
                elif "Breast Quadrant_" in col:
                    quad = col.replace("Breast Quadrant_", "").strip()
                    input_data[col] = 1 if quadrant == quad else 0
                else:
                    input_data[col] = 0

            features_df = pd.DataFrame([input_data])[feature_cols]
            X_scaled = pd.DataFrame(
                default_scaler.transform(features_df),
                columns=feature_cols,
                index=features_df.index,
            )

            prediction = int(default_model.predict(X_scaled)[0])
            probabilities = default_model.predict_proba(X_scaled)[0]

            classes = list(getattr(default_model, "classes_", [0, 1]))
            benign_prob = (
                float(probabilities[classes.index(0)]) * 100
                if 0 in classes
                else float(probabilities[0]) * 100
            )
            malignant_prob = (
                float(probabilities[classes.index(1)]) * 100
                if 1 in classes
                else float(probabilities[min(1, len(probabilities) - 1)]) * 100
            )

            class_label = "Malignant" if prediction == 1 else "Benign"
            confidence = (
                malignant_prob if prediction == 1 else benign_prob
            )

            st.markdown("---")
            st.markdown("### 📊 Diagnostic Output")

            m_col1, m_col2 = st.columns(2)
            card_class = (
                "diagnostic-card-malignant"
                if prediction == 1
                else "diagnostic-card-benign"
            )
            val_class = (
                "metric-value-malignant"
                if prediction == 1
                else "metric-value-benign"
            )

            with m_col1:
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="metric-title">Predicted Diagnosis</div>
                        <div class="{val_class}">{class_label.upper()}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with m_col2:
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="metric-title">Confidence Score</div>
                        <div class="{val_class}">{confidence:.1f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            res_col1, res_col2 = st.columns(2)
            res_col1.metric("Benign Probability", f"{benign_prob:.1f}%")
            res_col2.metric("Malignant Probability", f"{malignant_prob:.1f}%")

            if hasattr(default_scaler, "mean_") and hasattr(default_scaler, "scale_"):
                scaler_cols = list(
                    getattr(default_scaler, "feature_names_in_", feature_cols)
                )
                if len(scaler_cols) == len(default_scaler.mean_):
                    stats_df = pd.DataFrame(
                        {
                            "Feature": scaler_cols,
                            "Raw Input": [features_df[c].iloc[0] for c in scaler_cols],
                            "Training Mean": default_scaler.mean_,
                            "Training SD": default_scaler.scale_,
                            "Z-Score (Scaled)": [X_scaled[c].iloc[0] for c in scaler_cols],
                        }
                    )
                    with st.expander("📐 Feature Mean, SD & Scaled Values"):
                        st.dataframe(stats_df, use_container_width=True)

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
                    "❌ **Invalid Dataset Error:** This application is strictly restricted to **Breast Cancer datasets only**. "
                    "Please upload a valid breast cancer clinical or diagnostic dataset."
                )
                st.stop()

            st.success("✅ Valid Breast Cancer Dataset Verified Successfully!")
            st.write("### Dataset Preview:")
            st.dataframe(raw_df.head(), use_container_width=True)

            numeric_df = raw_df.select_dtypes(include=[np.number])
            if not numeric_df.empty:
                st.write("### 📐 Numeric Feature Summary (Mean & SD)")
                means = numeric_df.mean()
                sds = numeric_df.std(ddof=1)
                summary_stats = pd.DataFrame(
                    {
                        "Count": numeric_df.count(),
                        "Mean": means,
                        "SD (ddof=1)": sds,
                        "Mean ± SD": [
                            f"{m:.2f} ± {s:.2f}" for m, s in zip(means, sds)
                        ],
                    }
                )
                st.dataframe(summary_stats, use_container_width=True)

            proc_df = raw_df.copy()
            proc_df.columns = proc_df.columns.astype(str).str.strip()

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
                options=proc_df.columns,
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

                    y_raw = proc_df[target_col].dropna()
                    proc_df = proc_df.loc[y_raw.index]

                    le = LabelEncoder()
                    y = le.fit_transform(
                        proc_df[target_col].astype(str).str.strip()
                    )
                    unique_classes = np.unique(y)

                    if len(unique_classes) < 2:
                        st.error(
                            f"⚠️ Target column '{target_col}' contains only {len(unique_classes)} class. Classification requires at least 2 distinct classes."
                        )
                        st.stop()

                    X_df = proc_df.drop(columns=[target_col])
                    X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)
                    X_df = X_df.apply(pd.to_numeric, errors="coerce")
                    X_df = X_df.fillna(X_df.mean()).fillna(0)

                    corr_df = X_df.copy()
                    corr_df[target_col] = y

                    # 1. Correlation Matrix
                    st.markdown("---")
                    st.header("📊 Feature Correlation Matrix (Top Correlated Features)")
                    n_features_to_show = min(12, len(corr_df.columns))
                    top_corr_features = (
                        corr_df.corr()[target_col]
                        .abs()
                        .sort_values(ascending=False)
                        .head(n_features_to_show)
                        .index
                    )
                    fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
                    sns.heatmap(
                        corr_df[top_corr_features].corr(),
                        annot=True,
                        fmt=".2f",
                        cmap="coolwarm",
                        vmin=-1.0,
                        vmax=1.0,
                        linewidths=0.5,
                        ax=ax_corr,
                    )
                    ax_corr.set_title("Top Correlated Features Matrix", fontsize=14, pad=12)
                    plt.xticks(rotation=90)
                    plt.yticks(rotation=0)
                    st.pyplot(fig_corr)
                    plt.close(fig_corr)

                    # 2. Box Plots
                    st.markdown("---")
                    st.header("📦 Feature Distributions by Diagnosis")
                    plot_features = [c for c in corr_df.columns if c != target_col][:12]
                    if plot_features:
                        cols_per_row = 3
                        rows = (len(plot_features) + cols_per_row - 1) // cols_per_row
                        fig_box, axes_box = plt.subplots(
                            rows, cols_per_row, figsize=(16, rows * 3.5)
                        )
                        axes_box = np.atleast_1d(axes_box).flatten()
                        box_df = corr_df.copy()
                        box_df["Diagnosis_Label"] = le.inverse_transform(box_df[target_col])
                        palette = (
                            ["#3e647d", "#41ab79"]
                            if len(le.classes_) == 2
                            else sns.color_palette("Set2", len(le.classes_))
                        )
                        for idx, feat in enumerate(plot_features):
                            sns.boxplot(
                                data=box_df,
                                x="Diagnosis_Label",
                                y=feat,
                                palette=palette,
                                ax=axes_box[idx],
                            )
                            axes_box[idx].set_title(f"{feat} by Target", fontsize=10)
                            axes_box[idx].set_xlabel("Diagnosis")
                        for j in range(len(plot_features), len(axes_box)):
                            fig_box.delaxes(axes_box[j])
                        plt.tight_layout()
                        st.pyplot(fig_box)
                        plt.close(fig_box)

                    # 3. Train & Evaluate Models
                    X = X_df.values
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=y
                        )
                    except ValueError:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )

                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    X_full_scaled = StandardScaler().fit_transform(X)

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
                            RandomForestClassifier(n_estimators=100, random_state=42),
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
                    class_labels = [str(c) for c in le.classes_]
                    min_class_count = int(np.bincount(y).min())
                    cv_splits = min(5, min_class_count)

                    st.markdown("---")
                    st.header("🔍 Individual Model Performance Diagnostics")
                    cm_mode = st.radio(
                        "Confusion Matrix Display Mode",
                        options=[
                            "Counts + Row % (Recall)",
                            "Raw Counts Only",
                            "Normalized by True Class (%)",
                            "Normalized Overall (%)",
                        ],
                        horizontal=True,
                    )

                    for m_name, (m_obj, use_scaled) in models.items():
                        X_tr = X_train_scaled if use_scaled else X_train
                        X_te = X_test_scaled if use_scaled else X_test
                        X_cv = X_full_scaled if use_scaled else X

                        m_obj.fit(X_tr, y_train)
                        y_pred = m_obj.predict(X_te)
                        y_proba = (
                            m_obj.predict_proba(X_te)
                            if hasattr(m_obj, "predict_proba")
                            else None
                        )

                        acc = accuracy_score(y_test, y_pred)
                        prec = precision_score(
                            y_test, y_pred, average="weighted", zero_division=0
                        )
                        rec = recall_score(
                            y_test, y_pred, average="weighted", zero_division=0
                        )
                        f1 = f1_score(
                            y_test, y_pred, average="weighted", zero_division=0
                        )

                        roc_auc = np.nan
                        if y_proba is not None:
                            try:
                                if len(unique_classes) == 2:
                                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                                else:
                                    roc_auc = roc_auc_score(
                                        y_test,
                                        y_proba,
                                        multi_class="ovr",
                                        average="weighted",
                                    )
                            except Exception:
                                roc_auc = np.nan

                        if cv_splits >= 2:
                            cv = StratifiedKFold(
                                n_splits=cv_splits, shuffle=True, random_state=42
                            )
                            cv_scores = cross_val_score(
                                m_obj, X_cv, y, cv=cv, scoring="accuracy"
                            )
                            cv_mean = float(np.mean(cv_scores))
                            cv_sd = float(np.std(cv_scores, ddof=1))
                        else:
                            cv_mean, cv_sd = np.nan, np.nan

                        cm = confusion_matrix(y_test, y_pred)
                        row_dict = {
                            "Model": m_name,
                            "Test Accuracy": acc,
                            "CV Acc Mean": cv_mean,
                            "CV Acc SD": cv_sd,
                            "CV Acc (Mean ± SD)": (
                                f"{cv_mean:.3f} ± {cv_sd:.3f}"
                                if not np.isnan(cv_mean)
                                else "N/A"
                            ),
                            "Precision": prec,
                            "Recall": rec,
                            "F1-Score": f1,
                            "ROC-AUC": roc_auc,
                        }
                        if cm.shape == (2, 2):
                            tn, fp, fn, tp = cm.ravel()
                            row_dict.update(
                                {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
                            )
                        results_list.append(row_dict)

                        st.subheader(f"Model: {m_name}")
                        col_cm, col_roc = st.columns(2)

                        with col_cm:
                            cm_row_pct = (
                                cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                            ) * 100
                            cm_all_pct = cm / max(cm.sum(), 1) * 100

                            if cm_mode == "Raw Counts Only":
                                heat_data, fmt, annot_data, cbar_label, cmap_name = (
                                    cm, "d", True, "Count", "coolwarm"
                                )
                            elif cm_mode == "Normalized by True Class (%)":
                                heat_data, fmt, annot_data, cbar_label, cmap_name = (
                                    cm_row_pct, ".1f", True, "Row %", "Reds"
                                )
                            elif cm_mode == "Normalized Overall (%)":
                                heat_data, fmt, annot_data, cbar_label, cmap_name = (
                                    cm_all_pct, ".1f", True, "Overall %", "Reds"
                                )
                            else:
                                heat_data, fmt, cbar_label, cmap_name = (
                                    cm_row_pct, "", "Row %", "Reds"
                                )
                                role_tags = (
                                    np.array([["TN", "FP"], ["FN", "TP"]])
                                    if cm.shape == (2, 2)
                                    else None
                                )
                                annot_data = np.empty_like(cm, dtype=object)
                                for r in range(cm.shape[0]):
                                    for c in range(cm.shape[1]):
                                        tag = (
                                            f"\n({role_tags[r, c]})"
                                            if role_tags is not None
                                            else ""
                                        )
                                        annot_data[r, c] = (
                                            f"{cm[r, c]}\n{cm_row_pct[r, c]:.1f}%{tag}"
                                        )

                            fig_cm, ax_cm = plt.subplots(figsize=(5.6, 4.4))
                            sns.heatmap(
                                heat_data,
                                annot=annot_data,
                                fmt=fmt,
                                cmap=cmap_name,
                                xticklabels=class_labels,
                                yticklabels=class_labels,
                                cbar_kws={"label": cbar_label},
                                linewidths=0.8,
                                linecolor="#ffffff",
                                ax=ax_cm,
                            )
                            ax_cm.set_title(f"Confusion Matrix — {m_name}", fontsize=11)
                            ax_cm.set_xlabel("Predicted Diagnosis")
                            ax_cm.set_ylabel("Actual Diagnosis")
                            st.pyplot(fig_cm)

                            buf_cm = io.BytesIO()
                            fig_cm.savefig(
                                buf_cm, format="png", dpi=300, bbox_inches="tight"
                            )
                            buf_cm.seek(0)
                            plt.close(fig_cm)

                            st.download_button(
                                label=f"Download {m_name} Confusion Matrix",
                                data=buf_cm.getvalue(),
                                file_name=f"cm_{m_name.lower().replace(' ', '_')}.png",
                                mime="image/png",
                                key=f"dl_cm_{m_name}",
                            )

                        with col_roc:
                            fig_roc, ax_roc = plt.subplots(figsize=(5.6, 4.4))
                            if len(unique_classes) == 2 and y_proba is not None:
                                fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                                ax_roc.plot(
                                    fpr,
                                    tpr,
                                    color="#dc2626",
                                    lw=2,
                                    label=f"AUC = {roc_auc:.3f}",
                                )
                                ax_roc.plot([0, 1], [0, 1], "--", color="#94a3b8")
                                ax_roc.legend(loc="lower right")
                            else:
                                ax_roc.text(
                                    0.5,
                                    0.5,
                                    "ROC Curve unavailable for multi-class/no proba",
                                    ha="center",
                                    va="center",
                                )
                            ax_roc.set_title(f"ROC Curve — {m_name}", fontsize=11)
                            ax_roc.set_xlabel("False Positive Rate")
                            ax_roc.set_ylabel("True Positive Rate")
                            st.pyplot(fig_roc)
                            plt.close(fig_roc)

                    st.markdown("---")
                    st.header("🏆 Model Comparison Summary (with Mean ± SD)")
                    results_df = pd.DataFrame(results_list).sort_values(
                        by="CV Acc Mean", ascending=False, na_position="last"
                    )
                    st.dataframe(results_df, use_container_width=True)

        except Exception as exc:
            st.error(f"Error processing dataset: {exc}")
