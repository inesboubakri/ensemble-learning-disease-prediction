# Ensemble Learning for Disease Prediction: a reproduction study

Advanced Machine Learning course, **Project: Ensemble Learning (classification)**

We reproduce the study of **Mahajan et al. (2024)**, *A comparative evaluation of machine learning ensemble
approaches for disease prediction using multiple datasets*, Health and Technology 14:597–613
([doi:10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w)):
the article compares 15 ensemble methods on 16 disease datasets. We compare **6 of them** on the **same 16 datasets**:

| Family | Methods |
|---|---|
| Bagging | Bagging, Random Forest |
| Boosting | AdaBoost, Gradient Boosting, XGBoost |
| Stacking | decision tree + k-NN + Naive Bayes + logistic regression, combined by a logistic regression |

Scores: Accuracy, Precision, Recall, F1, AUC and confusion matrices.

While preparing the data we found and corrected several problems in the public files (duplicated rows, data leakage,
a wrong target column, reversed labels). Every decision is explained in the notebook.

The notebook, the report and the presentation are written in **French**.

## Main results

| Method | Accuracy, 1 split (16 datasets) | Accuracy, 10 splits (14 datasets) | Average rank |
|---|---|---|---|
| Stacking | 81.3 % | **82.9 %** | 2.93 |
| Random Forest | 81.3 % | 82.4 % | **2.89** |
| XGBoost | 81.1 % | 82.2 % | 3.39 |
| Gradient Boosting | 80.9 % | 82.1 % | 3.64 |
| Bagging | 79.4 % | 81.9 % | 4.36 |
| AdaBoost | 79.9 % | 81.0 % | 3.79 |

* Stacking is often in front, but the differences are **not significant** (Friedman test, p = 0.27).
* Duplicated rows and data leakage raise the accuracy by **6 to 28 points**: data quality matters more than the choice of the method.

The 10-split test leaves out D03 (same patients as D02) and D15 (too long to run).

## Project structure

```
Ensemble_Learning-Project/
├── README.md                     <- this file
├── requirements.txt              <- Python libraries
├── article/
│   └── scientific_article.pdf    <- the reference article
├── data/
│   ├── raw_data/                 <- the 16 datasets exactly as downloaded (D01 ... D16)
│   └── cleaned_data/             <- the 16 datasets after cleaning (created by the notebook)
├── notebooks/
│   └── Ensemble_Learning_version_finale.ipynb   <- the whole project, step by step
├── results/
│   ├── tables/                   <- all result tables (CSV)
│   └── figures/                  <- all figures (PNG) of the notebook
├── report/                       <- final report (PDF)
└── presentation/                 <- final presentation (PPTX)
```

## Installation

You need **Python 3.12** (the version we used).

```powershell
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 2. install the libraries
pip install -r requirements.txt
```

> `requirements.txt` fixes the exact version of every library we installed, so everybody gets the same results.
> scikit-learn stays at **1.6.1**: on some Windows computers, *Smart App Control* blocks a compiled file of
> the newest scikit-learn version (error `DLL load failed ... a bloqué ce fichier`); version 1.6.1 works.

## How to run

```powershell
jupyter notebook notebooks/Ensemble_Learning_version_finale.ipynb
```

Then **Kernel → Restart & Run All**. The notebook:

1. reads the raw datasets from `data/raw_data/`, cleans them and writes `data/cleaned_data/`
2. transforms the data and tests new variables, PCA and feature selection
3. runs the main experiment (6 methods × 16 datasets, GridSearchCV with 5-fold CV), a few minutes
4. repeats it on 10 different splits and runs a Friedman test, about 6 minutes
5. measures the effect of the duplicates and of the leakage
6. saves all the tables and figures in `results/`

To skip the 10-split experiment, set `RUN_STABILITY = False` in section 8.8: the saved file
`results/tables/14_stabilite_10_decoupages.csv` is loaded instead.

The main experiment uses the random seed `42`, and the library versions are fixed, so the results are reproducible
(only the training times change from one run to another).

## Datasets

All datasets are public. The raw files are included in `data/raw_data/`. Sources (references [26]–[41] of the article):

| # | Dataset | Source |
|---|---|---|
| D01 | Heart Disease Dataset (Comprehensive) | https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final |
| D02 | Health care: Heart attack possibility | https://www.kaggle.com/datasets/nareshbhat/health-care-data-set-on-heart-attack-possibility |
| D03 | Heart Disease Dataset | https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset |
| D04 | Heart Failure Prediction | https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data |
| D05 | Liver Disorders (BUPA) | https://archive.ics.uci.edu/dataset/60/liver+disorders |
| D06 | Indian Liver Patient Dataset (ILPD) | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset |
| D07 | COVID-19 Effect on Liver Cancer Prediction | https://www.kaggle.com/datasets/fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset |
| D08 | Early-stage diabetes risk prediction | https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset |
| D09 | Diabetes (Pima Indians) | https://www.kaggle.com/datasets/abdallamahgoub/diabetes |
| D10 | Diabetes Dataset 2019 | https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019 |
| D11 | Diabetic Retinopathy Debrecen | https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen |
| D12 | Chronic Kidney Disease | https://www.kaggle.com/datasets/mansoordaku/ckdisease |
| D13 | Chronic Kidney Disease (v2) | https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease |
| D14 | Kidney Stone (urine analysis) | https://www.kaggle.com/datasets/harshghadiya/kidneystone |
| D15 | Skin Cancer MNIST: HAM10000 (metadata file only) | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 |
| D16 | Dermatology | https://archive.ics.uci.edu/dataset/33/dermatology |

## Main references

* Mahajan P., Uddin S., Hajati F., Moni M. A., Gide E. (2024). A comparative evaluation of machine learning
  ensemble approaches for disease prediction using multiple datasets. *Health and Technology*, 14, 597–613.
* Breiman L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140.
* Breiman L. (2001). Random forests. *Machine Learning*, 45, 5–32.
* Freund Y., Schapire R. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *JCSS*, 55, 119–139.
* Friedman J. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29, 1189–1232.
* Wolpert D. (1992). Stacked generalization. *Neural Networks*, 5, 241–259.
* Chen T., Guestrin C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
* Demšar J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30.
* Pedregosa F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
