
import os
import csv
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AquaSentinel | Pipeline Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f1fbf9 0%, #e5f5f1 100%);
    color: #173e38;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3, h4 {
    color: #104c43 !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #355c55;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #064e48 0%, #083d3b 100%);
}

[data-testid="stSidebar"] * {
    color: #f0fffb;
}

/* Keep native sidebar expand/collapse controls visible. */

/* Sensor input text */
.stNumberInput input,
.stTextArea textarea {
    color: #172f2b !important;
    -webkit-text-fill-color: #172f2b !important;
    font-weight: 650 !important;
    background-color: #ffffff !important;
}

.stNumberInput label,
.stTextArea label {
    color: #204e45 !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(110deg, #087f73, #13a38e);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 650;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #05675f, #087f73);
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(5, 103, 95, 0.2);
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #ffffff, #e5f7f1);
    border: 1px solid #c7e8dc;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 4px 14px rgba(15, 80, 67, 0.07);
    animation: fadeIn 0.5s ease;
}

.metric-label {
    color: #52776e;
    font-size: 0.9rem;
    font-weight: 600;
}

.metric-value {
    color: #104c43;
    font-size: 1.6rem;
    font-weight: 750;
    margin-top: 7px;
}

/* Result cards */
.result-normal {
    background: #e5f6ec;
    border-left: 6px solid #269b65;
    border-radius: 12px;
    padding: 20px;
}

.result-leak {
    background: #fff0ed;
    border-left: 6px solid #e46b55;
    border-radius: 12px;
    padding: 20px;
}

hr {
    border-color: #c9e1da !important;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SENSOR DEFINITIONS
# =========================================================

SENSOR_NAMES = [
    "Pressure 1 Out",
    "Pressure 2 Out",
    "Pressure 3 In",
    "Pressure 4 In",
    "Water Flow 1",
    "Water Flow 2",
    "Water Flow 3",
    "Water Flow 4",
    "VFD 1",
    "VFD 2",
    "VFD 3",
    "VFD 4-1",
    "VFD 4-2",
    "Analog Valve 1",
    "Analog Valve 2"
]

FEATURE_NAMES = [
    "pressure_mean",
    "pressure_range",
    "flow_mean",
    "flow_range",
    "valve_difference"
]

MODEL_PATH = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "aquasentinel_demo_model.joblib")
)


# =========================================================
# 4. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Expected a dictionary model artifact."
        )

    model = artifact["model"]
    feature_columns = list(artifact["features"])
    threshold = float(artifact["threshold"])

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support predict_proba."
        )

    if 1 not in list(model.classes_):
        raise ValueError(
            "The model does not contain leakage class 1."
        )

    return model, feature_columns, threshold


try:
    model, feature_columns, threshold = load_model()
    MODEL_READY = True

except Exception as error:
    MODEL_READY = False
    MODEL_ERROR = str(error)


# =========================================================
# 5. SESSION STATE
# =========================================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "bulk_loaded" not in st.session_state:
    st.session_state.bulk_loaded = False

for index in range(len(SENSOR_NAMES)):

    key = f"sensor_{index}"

    if key not in st.session_state:
        st.session_state[key] = 0.0


# =========================================================
# 6. FEATURE ENGINEERING FUNCTION
# =========================================================

def build_model_input(values):

    values = np.asarray(values, dtype=float)

    if len(values) != 15:
        raise ValueError("Exactly 15 sensor readings are required.")

    if not np.isfinite(values).all():
        raise ValueError("All sensor readings must be finite.")

    pressure_values = values[0:4]
    flow_values = values[4:8]

    engineered_features = {
        "pressure_mean": float(np.mean(pressure_values)),

        "pressure_range": float(
            np.max(pressure_values) - np.min(pressure_values)
        ),

        "flow_mean": float(np.mean(flow_values)),

        "flow_range": float(
            np.max(flow_values) - np.min(flow_values)
        ),

        "valve_difference": float(
            abs(values[13] - values[14])
        )
    }

    sensor_data = dict(zip(SENSOR_NAMES, values.tolist()))

    all_features = {
        **sensor_data,
        **engineered_features
    }

    missing_features = [
        name for name in feature_columns
        if name not in all_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    input_df = pd.DataFrame(
        [[all_features[name] for name in feature_columns]],
        columns=feature_columns
    )

    return input_df, engineered_features


# =========================================================
# 7. BULK INPUT PARSER
# =========================================================

def parse_sensor_values(text):

    text = text.strip()

    if not text:
        raise ValueError("Please paste sensor readings.")

    if "\t" in text:
        delimiter = "\t"
    elif "," in text:
        delimiter = ","
    elif ";" in text:
        delimiter = ";"
    else:
        raise ValueError(
            "Separate the 15 readings using tabs, commas or semicolons."
        )

    rows = list(
        csv.reader(io.StringIO(text), delimiter=delimiter)
    )

    nonempty_rows = [
        row for row in rows
        if any(value.strip() for value in row)
    ]

    if len(nonempty_rows) != 1:
        raise ValueError(
            "Paste exactly one row of sensor readings."
        )

    if len(nonempty_rows[0]) != 15:
        raise ValueError(
            f"Expected 15 values, received {len(nonempty_rows[0])}."
        )

    values = [
        float(value.strip())
        for value in nonempty_rows[0]
    ]

    if not np.isfinite(values).all():
        raise ValueError(
            "Sensor readings must be finite numbers."
        )

    return values


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## 💧 AquaSentinel")
    st.caption("Pipeline Intelligence Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Pipeline Analysis",
            "About"
        ],
        key="navigation_page"
    )

    st.divider()

    st.markdown("### SYSTEM INFORMATION")
    st.markdown("**Model:** Logistic Regression")
    st.markdown("**Dataset:** WDSEventDB")
    st.markdown("**Sensor inputs:** 15")
    st.markdown("**Engineered features:** 5")
    st.markdown("**Status:** Experimental")

    if MODEL_READY:
        st.success("Model loaded successfully")
    else:
        st.error("Model unavailable")


# =========================================================
# 9. HEADER
# =========================================================

st.markdown("""
# 💧 AquaSentinel

### AI-Based Water Pipeline Leakage Detection

**SYSTEM STATUS · RESEARCH PROTOTYPE**
""")

st.divider()

if not MODEL_READY:
    st.error(f"Model loading failed: {MODEL_ERROR}")
    st.stop()


# =========================================================
# 10. DASHBOARD HOME
# =========================================================

if page == "Dashboard":

    st.header("System Overview")

    st.write(
        "AquaSentinel investigates machine-learning-based "
        "detection of water pipeline leakage patterns."
    )

    columns = st.columns(3)

    overview = [
        ("15", "Original sensor inputs"),
        ("5", "Engineered features"),
        ("13,851", "Dataset observations")
    ]

    for column, (value, label) in zip(columns, overview):

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.header("How AquaSentinel Works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("""
        <div class="metric-card">
            <h3>01 · Sensor Input</h3>
            <p>Enter or paste pipeline sensor measurements.</p>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="metric-card">
            <h3>02 · Feature Engineering</h3>
            <p>Calculate five additional features from sensor readings.</p>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="metric-card">
            <h3>03 · ML Prediction</h3>
            <p>Estimate the probability of a leakage-class pattern.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Select Pipeline Analysis from the sidebar to enter "
        "sensor readings and run a prediction."
    )


# =========================================================
# 11. PIPELINE ANALYSIS
# =========================================================

elif page == "Pipeline Analysis":

    st.header("Pipeline Analysis")

    st.write(
        "Enter sensor readings manually or paste one complete "
        "row from your dataset."
    )

    # ---------------------------------------------
    # BULK PASTE
    # ---------------------------------------------

    with st.expander(
        "📋 Bulk Paste Sensor Readings",
        expanded=True
    ):

        bulk_text = st.text_area(
            "Paste exactly 15 sensor values",
            placeholder=(
                "Paste one tab-separated or comma-separated row here..."
            ),
            height=100,
            key="bulk_text"
        )

        if st.button("Load Sensor Readings"):

            try:
                parsed_values = parse_sensor_values(bulk_text)

                # Update all widget states before rerun.
                for index, value in enumerate(parsed_values):
                    st.session_state[f"sensor_{index}"] = value

                st.session_state.analysis_result = None
                st.session_state.bulk_loaded = True

                st.success("Sensor readings loaded successfully!")
                st.rerun()

            except (ValueError, TypeError) as error:
                st.error(str(error))

    if st.session_state.bulk_loaded:
        st.success("15 sensor readings are loaded.")

    # ---------------------------------------------
    # MANUAL INPUTS
    # ---------------------------------------------

    st.divider()
    st.subheader("Sensor Measurements")

    left_column, right_column = st.columns(2)

    sensor_values = [0.0] * 15

    with left_column:

        st.markdown("### Pressure Sensors")

        for index in range(4):

            sensor_values[index] = st.number_input(
                SENSOR_NAMES[index],
                key=f"sensor_{index}",
                format="%.6f"
            )

        st.markdown("### Water Flow Sensors")

        for index in range(4, 8):

            sensor_values[index] = st.number_input(
                SENSOR_NAMES[index],
                key=f"sensor_{index}",
                format="%.6f"
            )

    with right_column:

        st.markdown("### VFD Sensors")

        for index in range(8, 13):

            sensor_values[index] = st.number_input(
                SENSOR_NAMES[index],
                key=f"sensor_{index}",
                format="%.6f"
            )

        st.markdown("### Analog Valve Sensors")

        for index in range(13, 15):

            sensor_values[index] = st.number_input(
                SENSOR_NAMES[index],
                key=f"sensor_{index}",
                format="%.6f"
            )

    # ---------------------------------------------
    # FEATURE ENGINEERING
    # ---------------------------------------------

    try:

        input_df, engineered_features = build_model_input(
            sensor_values
        )

    except Exception as error:

        st.error(f"Feature calculation failed: {error}")
        st.stop()

    st.divider()
    st.subheader("Calculated Features")

    feature_columns_ui = st.columns(5)

    for column, (name, value) in zip(
        feature_columns_ui,
        engineered_features.items()
    ):

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {name.replace('_', ' ').title()}
                    </div>
                    <div class="metric-value">
                        {value:.4f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with st.expander("View engineered features as a table"):

        st.dataframe(
            pd.DataFrame([engineered_features]),
            use_container_width=True,
            hide_index=True
        )

    # ---------------------------------------------
    # PREDICTION
    # ---------------------------------------------

    st.divider()
    st.subheader("Leakage Detection Analysis")

    if st.button(
        "Analyze Pipeline",
        type="primary",
        use_container_width=True
    ):

        try:

            probabilities = model.predict_proba(input_df)[0]

            positive_index = list(model.classes_).index(1)

            leakage_probability = float(
                probabilities[positive_index]
            )

            prediction = int(
                leakage_probability >= threshold
            )

            st.session_state.analysis_result = {
                "probability": leakage_probability,
                "prediction": prediction,
                "threshold": threshold,
                "sensor_values": tuple(sensor_values)
            }

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    # ---------------------------------------------
    # DISPLAY RESULT
    # ---------------------------------------------

    result = st.session_state.analysis_result

    if result is not None:

        if tuple(sensor_values) != result["sensor_values"]:

            st.info(
                "Sensor readings have changed. "
                "Run the analysis again to update the result."
            )

        else:

            probability = result["probability"]
            prediction = result["prediction"]
            result_threshold = result["threshold"]

            st.markdown("### Analysis Result")

            result_col1, result_col2 = st.columns(2)

            result_col1.metric(
                "Leakage Probability",
                f"{probability * 100:.2f}%"
            )

            result_col2.metric(
                "Decision Threshold",
                f"{result_threshold * 100:.0f}%"
            )

            st.progress(
                float(np.clip(probability, 0.0, 1.0))
            )

            if prediction == 1:

                st.markdown("""
                <div class="result-leak">
                    <h3 style="color:#873b30;">
                        Potential Leakage Pattern Detected
                    </h3>
                    <p style="color:#873b30;">
                        The model predicts a leakage-class pattern.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-normal">
                    <h3 style="color:#175b3d;">
                        Normal Pattern Predicted
                    </h3>
                    <p style="color:#175b3d;">
                        The model predicts a normal-class pattern.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                "Experimental model prediction. "
                "This does not confirm the physical condition "
                "of the pipeline."
            )

            with st.expander("View the 15 input readings"):

                st.dataframe(
                    pd.DataFrame(
                        [result["sensor_values"]],
                        columns=SENSOR_NAMES
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            if st.button("Clear Analysis Result"):

                st.session_state.analysis_result = None
                st.rerun()


# =========================================================
# 12. ABOUT PAGE
# =========================================================

elif page == "About":

    st.header("About AquaSentinel")

    st.write(
        "AquaSentinel is an experimental machine-learning research "
        "prototype that investigates water pipeline sensor patterns "
        "associated with leakage."
    )

    st.subheader("Technical Architecture")

    st.markdown("""
    - **Dataset:** WDSEventDB
    - **Model:** Logistic Regression
    - **Preprocessing:** StandardScaler
    - **Input:** 15 original sensor measurements
    - **Feature Engineering:** 5 derived features
    - **Interface:** Streamlit
    - **Model Artifact:** Joblib
    """)

    st.subheader("Research Prototype Limitations")

    st.warning("""
    - The model was trained using the available WDSEventDB dataset.
    - It has not been independently validated on new field data.
    - Performance varied across the three held-out leakage events.
    - Use the same sensor units and measurement conventions as the dataset.
    - Do not use predictions for real-world operational decisions.
    """)

    st.markdown(
        "Dataset: [WDSEventDB on Zenodo]"
        "(https://zenodo.org/records/17547955)"
    )


# =========================================================
# 13. FOOTER
# =========================================================

st.divider()

st.caption(
    "AquaSentinel | AI for Infrastructure Research | "
    "Experimental Research Prototype"
)
