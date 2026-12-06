# AquaSentinel

**AI-based water pipeline leakage detection — experimental research prototype**

AquaSentinel explores whether pressure, water-flow, VFD, and analog-valve sensor measurements contain patterns associated with water-pipeline leakage. The project combines exploratory data analysis, feature engineering, event-based machine-learning experiments, and a Streamlit demonstration application.

## Project status

This is an **experimental prototype**, not a production or industrially validated leakage-detection system. Model performance varies across leakage events. The notebook includes event-based evaluation and error analysis; results should be interpreted per event rather than as a guarantee of real-world performance.

## Repository structure

```text
AquaSentinel/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── WDSEventDB/                 # Obtain separately; not committed
├── models/
│   └── aquasentinel\_demo\_model.joblib
└── notebooks/
    └── AquaSentinel\_explore\_data\_cleaned.ipynb
```

## Dataset

The notebook uses **WDSEventDB**, containing clean and leakage sensor observations.

* Dataset DOI: https://doi.org/10.5281/zenodo.17547955
* Expected location: `data/WDSEventDB/`
* Expected folders: `Clean/` and `Leakage/`
* Expected files: `CleanData.xlsx`, `LeakEvent1.xlsx`, `LeakEvent2.xlsx`, and `LeakEvent3.xlsx`

The dataset is not included in this repository. Download it from its source and place the extracted files in the expected directory structure. Review the dataset's licence and terms before redistributing it.

## Setup

Run these commands from the project root in Windows Command Prompt:

```cmd
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

Open the notebook:

```cmd
.venv\\Scripts\\python.exe -m notebook
```

Open `notebooks/AquaSentinel\_explore\_data\_cleaned.ipynb` and run the cells from top to bottom.

The notebook resolves project paths relative to the project root, so it can be opened from the root folder or its `notebooks` subfolder.

## Run the Streamlit application

After the dataset and demonstration model are available:

```cmd
.venv\\Scripts\\python.exe -m streamlit run app.py
```

## Notebook workflow

1. Initial dataset inspection and label analysis.
2. Leakage-event transition and sensor-behaviour investigation.
3. Combined dataset analysis and feature engineering.
4. Baseline model comparison using leave-one-leakage-event-out evaluation.
5. Random Forest diagnostics and threshold-tuning experiments.
6. Saving a Logistic Regression demonstration model.

## Important evaluation caveat

The demonstration model is fitted on all available observations for use by the application. Its predictions are therefore **not** an independent test of generalisation. Use the event-based evaluation experiments when discussing model performance. Do not describe this prototype as production-ready or independently validated.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, Jupyter Notebook, and Streamlit. 







\## Application Screenshots



\### Application Overview

!\[AquaSentinel Application](screenshots/app\_overview.png)



\### Sensor Input Interface

!\[Sensor Inputs](screenshots/sensor\_inputs.png)



\### Leakage Prediction Result

!\[Prediction Result](screenshots/prediction\_result.png)



