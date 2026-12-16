# ==============================================================================
# Gastric Signet-Ring Cell Carcinoma: Distant Metastasis (M1) Prediction App
# Local deployment with Streamlit
#
# Model: XGBoost Classifier
# Outcome: M.stage (0 = M0, 1 = M1)
# Feature set:
#   Age, T.stage, N.stage, Surgery, Radiation,
#   Marital.status.1, Marital.status.2
#
# Age is standardized using Training-cohort statistics only.
# ==============================================================================

from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components
import xgboost as xgb

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and page configuration
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Gastric_SignetRing_M1_XGB.pkl"
CONFIG_PATH = BASE_DIR / "feature_names.json"

st.set_page_config(
    page_title="Gastric Signet-Ring Cell Carcinoma M1 Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 2. Load deployment configuration
# ==============================================================================

if not CONFIG_PATH.exists():
    st.error(f"Configuration file not found: {CONFIG_PATH}")
    st.stop()

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    APP_CONFIG = json.load(f)

FEATURES = APP_CONFIG["features"]
FEATURE_LABELS = APP_CONFIG["feature_labels"]
AGE_MEAN = float(APP_CONFIG["age_standardization"]["mean"])
AGE_SD = float(APP_CONFIG["age_standardization"]["sd"])
SEED = int(APP_CONFIG.get("random_state", 7))

# ==============================================================================
# 3. Page styling
# ==============================================================================

st.markdown(
    """
    <style>
        .main-title {
            text-align: center;
            color: #17324d;
            font-size: 2.0rem;
            font-weight: 750;
            margin-top: 0.2rem;
            margin-bottom: 0.25rem;
        }
        .sub-title {
            text-align: center;
            color: #60758a;
            font-size: 1.02rem;
            margin-bottom: 1.4rem;
        }
        .result-card {
            padding: 1.15rem 1.35rem;
            border-radius: 13px;
            border: 1px solid #e3eaf1;
            background: #f8fafc;
            margin: 0.5rem 0 1rem 0;
            color: #334155 !important;
            opacity: 1 !important;
        }

        /* Force all explanatory text inside the prediction-result card to be readable
           in both Streamlit light and dark themes. */
        .result-card p,
        .result-card p *,
        .result-card .small-note,
        .result-card .small-note * {
            color: #334155 !important;
            -webkit-text-fill-color: #334155 !important;
            opacity: 1 !important;
            text-shadow: none !important;
        }

        .result-card p strong {
            color: #172b4d !important;
            -webkit-text-fill-color: #172b4d !important;
            font-weight: 750 !important;
        }

        .result-card .small-note {
            color: #475569 !important;
            -webkit-text-fill-color: #475569 !important;
            font-size: 0.90rem !important;
            font-weight: 500 !important;
        }
        .result-m1 {
            border-left: 6px solid #c62828;
            background: #fff5f5;
        }
        .result-m0 {
            border-left: 6px solid #2e7d32;
            background: #f3fbf4;
        }
        .small-note {
            color: #5d6b78;
            font-size: 0.88rem;
        }
        /* Metric cards: keep the light card background and force readable text */
        div[data-testid="stMetric"] {
            background: #f7f9fc !important;
            border: 1px solid #e6ebf1 !important;
            padding: 0.8rem;
            border-radius: 10px;
        }

        /* Metric labels: Streamlit renders the small heading through nested elements.
           Apply the color to every nested node to override dark-theme inherited styles. */
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] label *,
        div[data-testid="stMetric"] small {
            color: #475569 !important;
            -webkit-text-fill-color: #475569 !important;
            opacity: 1 !important;
            font-weight: 600 !important;
        }

        /* Metric values */
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
            color: #172b4d !important;
            -webkit-text-fill-color: #172b4d !important;
            opacity: 1 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">Gastric Signet-Ring Cell Carcinoma</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Machine-learning prediction of distant metastasis (M1)</div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# 4. Load model package and construct SHAP explainer
# ==============================================================================

@st.cache_resource(show_spinner="Loading the XGBoost model and SHAP explainer...")
def load_model_resources():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place the model file in the same folder as app.py."
        )

    # This model package was serialized with XGBoost 3.2.0 and pandas 3.x.
    if int(pd.__version__.split(".")[0]) < 3:
        raise RuntimeError(
            f"Detected pandas {pd.__version__}. "
            "This model package requires pandas 3.x. "
            "Install the supplied requirements.txt in a fresh virtual environment."
        )

    with MODEL_PATH.open("rb") as f:
        package = pickle.load(f)

    if not isinstance(package, dict):
        raise TypeError("The supplied PKL file is not the expected model-package dictionary.")

    model = package.get("model")
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError("The PKL package does not contain a valid XGBClassifier.")

    saved_xgb_version = str(package.get("xgboost_version", ""))
    if saved_xgb_version and saved_xgb_version != xgb.__version__:
        raise RuntimeError(
            f"Model was saved with XGBoost {saved_xgb_version}, "
            f"but the current environment has XGBoost {xgb.__version__}. "
            "Please install the exact version listed in requirements.txt."
        )

    feature_cols = list(package.get("feature_cols", []))
    if feature_cols != FEATURES:
        raise ValueError(
            "The feature order in the PKL file does not match feature_names.json.\n"
            f"PKL features: {feature_cols}\n"
            f"Config features: {FEATURES}"
        )

    if package.get("outcome") != "M.stage":
        raise ValueError(
            f"Unexpected model outcome: {package.get('outcome')}. Expected M.stage."
        )

    x_train = package.get("X_train")
    if x_train is None:
        raise ValueError(
            "X_train is missing from the model package; it is required for the SHAP background."
        )

    if not isinstance(x_train, pd.DataFrame):
        x_train = pd.DataFrame(
            np.asarray(x_train),
            columns=feature_cols,
        )

    x_train = x_train.loc[:, feature_cols].astype(float)

    if x_train.empty or x_train.shape[1] != len(feature_cols):
        raise ValueError("The training background matrix is empty or has an invalid shape.")

    if not np.isfinite(x_train.to_numpy()).all():
        raise ValueError("The SHAP background matrix contains non-finite values.")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"M1 class (1) is not present in model.classes_: {classes}")

    positive_class_index = classes.index(1)

    # Use a fixed sample from the training cohort as SHAP background.
    background_n = min(
        int(APP_CONFIG.get("shap_background_n", 100)),
        len(x_train),
    )
    background = x_train.sample(
        n=background_n,
        random_state=SEED,
    )

    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output="probability",
    )

    return package, model, x_train, explainer, positive_class_index, background_n


try:
    (
        MODEL_PACKAGE,
        MODEL,
        X_TRAIN,
        EXPLAINER,
        POSITIVE_CLASS_INDEX,
        BACKGROUND_N,
    ) = load_model_resources()
except Exception as exc:
    st.error("The model could not be loaded.")
    st.exception(exc)
    st.stop()

# ==============================================================================
# 5. Encoding helpers
# ==============================================================================

T_STAGE_MAP = APP_CONFIG["encodings"]["T.stage"]
N_STAGE_MAP = APP_CONFIG["encodings"]["N.stage"]
SURGERY_MAP = APP_CONFIG["encodings"]["Surgery"]
RADIATION_MAP = APP_CONFIG["encodings"]["Radiation"]
MARITAL_MAP = APP_CONFIG["encodings"]["Marital.status"]

def make_model_input(
    age_years: int,
    t_stage_label: str,
    n_stage_label: str,
    surgery_label: str,
    radiation_label: str,
    marital_label: str,
):
    """Convert clinical inputs into the exact seven model features."""

    age_standardized = (float(age_years) - AGE_MEAN) / AGE_SD

    marital_values = MARITAL_MAP[marital_label]

    values = {
        "Age": age_standardized,
        "T.stage": float(T_STAGE_MAP[t_stage_label]),
        "N.stage": float(N_STAGE_MAP[n_stage_label]),
        "Surgery": float(SURGERY_MAP[surgery_label]),
        "Radiation": float(RADIATION_MAP[radiation_label]),
        "Marital.status.1": float(marital_values["Marital.status.1"]),
        "Marital.status.2": float(marital_values["Marital.status.2"]),
    }

    # Preserve the exact feature order used during model training.
    input_df = pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES,
        dtype=float,
    )

    return input_df, values


def extract_positive_class_shap(raw_values, positive_index, n_features):
    """Normalize SHAP output dimensions across SHAP versions."""
    if isinstance(raw_values, list):
        selected = np.asarray(raw_values[positive_index])
        if selected.ndim == 2:
            selected = selected[0]
        return np.asarray(selected, dtype=float).reshape(-1)

    values = np.asarray(raw_values)

    if values.ndim == 3:
        if values.shape[-1] > positive_index:
            values = values[0, :, positive_index]
        elif values.shape[0] > positive_index:
            values = values[positive_index, 0, :]
        else:
            raise ValueError(f"Unrecognized SHAP output shape: {values.shape}")

    elif values.ndim == 2:
        values = values[0]

    elif values.ndim != 1:
        raise ValueError(f"Unrecognized SHAP output shape: {values.shape}")

    values = np.asarray(values, dtype=float).reshape(-1)

    if len(values) != n_features:
        raise ValueError(
            f"SHAP feature count mismatch: {len(values)} values for {n_features} features."
        )

    return values


def extract_base_value(expected_value, positive_index):
    values = np.asarray(expected_value)

    if values.ndim == 0:
        return float(values)

    values = values.reshape(-1)

    if len(values) == 1:
        return float(values[0])

    return float(values[positive_index])


# ==============================================================================
# 6. Sidebar clinical input form
# ==============================================================================

st.sidebar.header("Patient Clinical Information")
st.sidebar.caption("Enter the patient's information and run the M1 prediction.")

with st.sidebar.form("m1_prediction_form"):
    age = st.number_input(
        "Age (years; age 90+ is coded as 90)",
        min_value=14,
        max_value=90,
        value=60,
        step=1,
    )

    t_stage_label = st.selectbox(
        "T Stage",
        options=list(T_STAGE_MAP.keys()),
        index=2,
    )

    n_stage_label = st.selectbox(
        "N Stage",
        options=list(N_STAGE_MAP.keys()),
        index=1,
    )

    surgery_label = st.selectbox(
        "Surgery of Primary Site",
        options=list(SURGERY_MAP.keys()),
        index=1,
    )

    radiation_label = st.selectbox(
        "Radiation",
        options=list(RADIATION_MAP.keys()),
        index=0,
    )

    marital_label = st.selectbox(
        "Marital Status",
        options=list(MARITAL_MAP.keys()),
        index=0,
    )

    submitted = st.form_submit_button(
        "Run M1 Prediction",
        type="primary",
        use_container_width=True,
    )

# ==============================================================================
# 7. Model information
# ==============================================================================

auc_results = MODEL_PACKAGE.get("auc_results", {})
training_auc = auc_results.get("Training", {}).get("AUC")
validation_auc = auc_results.get("Validation", {}).get("AUC")

cutoff = float(
    MODEL_PACKAGE.get(
        "cutoff",
        APP_CONFIG["classification_threshold"]["value"],
    )
)

cutoff_method = str(
    MODEL_PACKAGE.get(
        "cutoff_method",
        APP_CONFIG["classification_threshold"]["method"],
    )
)

st.markdown(
    """
    <div class="small-note">
    The model estimates the probability of distant metastasis (M1) using
    the seven predictors retained in the final XGBoost model.
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 8. Prediction and SHAP explanation
# ==============================================================================

if submitted:
    input_df, model_values = make_model_input(
        age_years=age,
        t_stage_label=t_stage_label,
        n_stage_label=n_stage_label,
        surgery_label=surgery_label,
        radiation_label=radiation_label,
        marital_label=marital_label,
    )

    try:
        predicted_probability = float(
            MODEL.predict_proba(input_df)[0, POSITIVE_CLASS_INDEX]
        )

        predicted_class = int(predicted_probability >= cutoff)
        class_mapping = MODEL_PACKAGE.get(
            "class_mapping",
            APP_CONFIG["class_mapping"],
        )
        predicted_label = class_mapping.get(
            predicted_class,
            "M1" if predicted_class == 1 else "M0",
        )

        st.markdown("---")
        st.subheader("Prediction Results")

        result_col, threshold_col, validation_col = st.columns(3)

        result_col.metric(
            "Model-estimated M1 probability",
            f"{predicted_probability * 100:.1f}%",
        )
        threshold_col.metric(
            "Training-derived cutoff",
            f"{cutoff * 100:.1f}%",
        )
        validation_col.metric(
            "Internal validation AUC",
            f"{validation_auc:.3f}" if validation_auc is not None else "Not available",
        )

        css_class = "result-m1" if predicted_class == 1 else "result-m0"
        result_text = "Predicted M1" if predicted_class == 1 else "Predicted M0"
        result_color = "#b71c1c" if predicted_class == 1 else "#1b5e20"

        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <h2 style="margin:0; color:{result_color};">{result_text}</h2>
                <p style="margin:0.55rem 0 0 0; color:#334155 !important; -webkit-text-fill-color:#334155 !important; opacity:1 !important;">
                    The model-estimated M1 probability is
                    <strong style="color:#172b4d !important; -webkit-text-fill-color:#172b4d !important;">{predicted_probability * 100:.1f}%</strong>.
                </p>
                <p class="small-note" style="margin:0.45rem 0 0 0; color:#475569 !important; -webkit-text-fill-color:#475569 !important; opacity:1 !important;">
                    Classification rule: probability ≥ {cutoff:.4f} → M1;
                    probability &lt; {cutoff:.4f} → M0.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"Cutoff selection: {cutoff_method}. "
            "The cutoff was determined in the training cohort and was not re-selected in the validation cohort."
        )

        # ----------------------------------------------------------------------
        # Encoded model input table
        # ----------------------------------------------------------------------

        clinical_display = {
            "Age": f"{age} years",
            "T.stage": t_stage_label,
            "N.stage": n_stage_label,
            "Surgery": surgery_label,
            "Radiation": radiation_label,
            "Marital.status.1": marital_label,
            "Marital.status.2": marital_label,
        }

        input_table = pd.DataFrame(
            {
                "Model feature": [
                    FEATURE_LABELS.get(feature, feature)
                    for feature in FEATURES
                ],
                "Clinical input": [
                    clinical_display[feature]
                    for feature in FEATURES
                ],
                "Value supplied to model": [
                    model_values[feature]
                    for feature in FEATURES
                ],
            }
        )

        with st.expander("View clinical inputs and encoded model data"):
            st.dataframe(
                input_table,
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                f"Age standardization: ({age} − {AGE_MEAN:.8f}) / {AGE_SD:.8f} "
                f"= {model_values['Age']:.6f}. "
                "The mean and SD were calculated from the training cohort only."
            )

        # ----------------------------------------------------------------------
        # SHAP explanation
        # ----------------------------------------------------------------------

        st.markdown("---")
        st.subheader("Individual Feature Contribution (SHAP)")

        with st.spinner("Calculating SHAP contributions for this patient..."):
            raw_shap_values = EXPLAINER.shap_values(input_df)

            shap_row = extract_positive_class_shap(
                raw_shap_values,
                POSITIVE_CLASS_INDEX,
                len(FEATURES),
            )

            base_value = extract_base_value(
                EXPLAINER.expected_value,
                POSITIVE_CLASS_INDEX,
            )

            reconstructed_probability = float(
                base_value + np.sum(shap_row)
            )

            reconstruction_error = abs(
                reconstructed_probability - predicted_probability
            )

        if reconstruction_error > 0.01:
            st.warning(
                "SHAP additivity check shows a small discrepancy "
                f"({reconstruction_error:.5f}). Interpret the force plot cautiously."
            )

        # Use original clinical age for display, while SHAP values are calculated
        # from the standardized age supplied to the model.
        force_display_values = np.asarray(
            [
                age,
                int(T_STAGE_MAP[t_stage_label]),
                int(N_STAGE_MAP[n_stage_label]),
                int(SURGERY_MAP[surgery_label]),
                int(RADIATION_MAP[radiation_label]),
                int(model_values["Marital.status.1"]),
                int(model_values["Marital.status.2"]),
            ],
            dtype=object,
        )

        shap_feature_names = [
            FEATURE_LABELS.get(feature, feature)
            for feature in FEATURES
        ]

        try:
            force_plot = shap.force_plot(
                base_value,
                shap_row,
                force_display_values,
                feature_names=shap_feature_names,
                matplotlib=False,
            )

            components.html(
                shap.getjs() + force_plot.html(),
                height=360,
                scrolling=True,
            )

        except Exception as shap_plot_error:
            st.warning(
                f"Interactive SHAP force plot could not be rendered: {shap_plot_error}"
            )

            shap_df = pd.DataFrame(
                {
                    "Feature": shap_feature_names,
                    "SHAP value": shap_row,
                }
            ).sort_values(
                "SHAP value",
                key=lambda values: values.abs(),
                ascending=False,
            )

            st.dataframe(
                shap_df,
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            "Positive SHAP values push the model output toward M1; "
            "negative SHAP values push it toward M0. "
            "The SHAP explanation describes this model's prediction, not a causal effect."
        )

    except Exception as exc:
        st.error(f"Prediction or SHAP calculation failed: {exc}")
        st.exception(exc)

else:
    st.info(
        "Enter the clinical variables in the left panel and click "
        "**Run M1 Prediction** to view the estimated M1 probability and SHAP explanation."
    )

# ==============================================================================
# 9. Model performance and technical details
# ==============================================================================

with st.expander("Model development and validation information"):
    info_col1, info_col2 = st.columns(2)

    info_col1.metric(
        "Training AUC",
        f"{training_auc:.4f}" if training_auc is not None else "Not available",
    )
    info_col2.metric(
        "Validation AUC",
        f"{validation_auc:.4f}" if validation_auc is not None else "Not available",
    )

    st.write(
        f"**Model:** {MODEL_PACKAGE.get('model_type', 'XGBClassifier')}"
    )
    st.write(
        f"**Outcome:** {MODEL_PACKAGE.get('outcome', 'M.stage')} "
        "(0 = M0; 1 = M1)"
    )
    st.write(
        f"**Training samples:** {len(X_TRAIN):,}"
    )
    st.write(
        f"**Number of predictors:** {len(FEATURES)}"
    )
    st.write(
        f"**SHAP background samples:** {BACKGROUND_N}"
    )
    st.write(
        f"**XGBoost version:** {xgb.__version__}"
    )
    st.write(
        "**Selected predictors:** " + ", ".join(FEATURES)
    )

    st.caption(
        "AUC evaluates discrimination and does not by itself establish probability calibration."
    )

# ==============================================================================
# 10. Disclaimer and footer
# ==============================================================================

st.markdown("---")
st.warning(
    "Research-use tool only. The model output is not a standalone diagnosis "
    "and must not replace clinical assessment, imaging, pathology, or multidisciplinary review."
)

st.caption(
    "Local deployment: patient inputs are processed by the local Streamlit application. "
    "The supplied PKL package also contains training/validation feature matrices and labels; "
    "do not upload this original package to a public GitHub repository or public hosting service."
)

st.markdown(
    "<div style='text-align:center; color:#8090a0; font-size:0.85rem;'>"
    "Gastric Signet-Ring Cell Carcinoma · M1 Prediction · XGBoost + SHAP"
    "</div>",
    unsafe_allow_html=True,
)
