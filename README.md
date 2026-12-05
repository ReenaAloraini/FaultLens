# FaultLens

**Explainable AI decision support for predictive maintenance**: ARTI402 course prject. 

FaultLens scores industrial machines for failure risk, ranks them in an inspection queue, explains each score, and suggests what to inspect. 

**Dataset:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).


## Features

- **Equipment health dashboard:** risk summary, charts and a filterable inspection queue.
- **Fault investigation:** SHAP explanation, comparison with healthy machines and suggested inspections.
- **What-if analysis:** change sensor values and see how the model's score responds.
- **Maintenance report:** CSV export of all observations or only the high-risk ones.
- **Data explorer and model insights:** data validation, EDA charts and evaluation results.

## How to run: 
1. **Virtual enviroment:** 
```bash
python -m venv .venv
.venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate          
pip install -r requirements.txt
```
2. **Training the models:** open `model_development.ipynb` and click **Run All**. (the app doesn't require training the models though as they have been trained, so this is kinda optional)
3. **Running the app:** `streamlit run app.py`.
4. **Testing with pytest:** 
```bash
pytest  
```

## How it works

Inputs: machine type, air and process temperature, rotational speed, torque and tool wear. The failure-mode columns and
the IDs are excluded to prevent data leakage.
1. **Cleaning the data:** fix types, then turn text values and impossible readings into missing values. Outliers are kept.
2. **Preparing the data:** fill missing values with the median (or most common type), scale the sensors and one-hot encode `Type`.
3. **Model:** a Random Forest, compared with a Logistic Regression baseline. The decision threshold (0.25) is chosen with
   the F2 score on training data, so that missed failures count more than false alarms.
4. **Explaining:** permutation importance shows which features matter overall, and SHAP explains each machine's score.


## Results

Held-out test set: 2,000 machines, 68 of which failed.

| Model | Threshold | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.15 | 0.415 | 0.574 | 0.899 | 0.421 |
| **Random Forest** | **0.25** | **0.651** | **0.794** | **0.958** | **0.786** |

The additional failure-type RF classifiers reach a test PR-AUC of 0.80 (heat dissipation), 0.92 (power) and 0.98 (overstrain).
Tool wear and random failures can't be predicted as it depends on no features, so the app doesn't show them.

## Project structure

```text
FaultLens/
├── app.py                    # Streamlit app 
├── model_development.ipynb   # validation, cleaning, EDA, training, evaluation
├── src/
│   ├── preprocessing.py      # loading, validation, cleaning
│   └── prediction.py         # scoring, risk, SHAP, suggestions, report
├── models/                   # trained models and metadata (created by the model_development notebook)
├── data/
│   ├── raw/                  # original dataset + 40 demo machines
│   └── clean/                # cleaned data (created by the model_development notebook)
├── tests/test_pipeline.py
├── .streamlit/config.toml    # colour theme  
└── config.yaml               # paths, features, valid ranges, risk thresholds
├── pytest.ini
├── requirements.txt
└── README.md
```


## Dataset and license

AI4I 2020 Predictive Maintenance Dataset by S. Matzka, obtained from kaggle: [Link](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020/data), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## AI assistance

This project was built with AI assistance. 
