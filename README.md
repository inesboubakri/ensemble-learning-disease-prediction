# Ensemble Learning for Disease Prediction: a reproduction study

Advanced Machine Learning course, **Project 2: Ensemble Learning (classification)**

We reproduce the study of **Mahajan et al. (2024)**, *A comparative evaluation of machine learning ensemble
approaches for disease prediction using multiple datasets*, Health and Technology 14:597–613
([doi:10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w)):
**15 ensemble methods** (bagging, boosting and stacking variants) compared on **16 disease datasets** with
Accuracy, Precision, Recall, F1, AUC, AUPRC and confusion matrices.

While reproducing it we found and corrected several problems in the data used by the article (duplicated rows,
data leakage, a wrong target column, a reversed label). Every decision is explained and demonstrated in the notebook.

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
│   └── Ensemble_Learning_Disease_Prediction.ipynb   <- the whole project, step by step
├── results/
│   ├── tables/                   <- all result tables (CSV) used in the report
│   └── figures/                  <- all figures (PNG) used in the report and presentation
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
jupyter notebook notebooks/Ensemble_Learning_Disease_Prediction.ipynb
```

Then **Kernel → Restart & Run All**. The notebook:

1. reads the raw datasets from `data/raw_data/`, cleans them one by one and writes `data/cleaned_data/`
2. defines the 15 ensemble methods (including our own Dagging and LogitBoost implementations)
3. runs the main experiment (15 methods × 16 datasets, GridSearchCV with 5-fold CV) **about 15–30 minutes**
4. builds all the tables and figures in `results/`
5. runs the extra experiments (duplicates, leakage, PCA)

To only look at the results without re-training everything, set `RUN_EXPERIMENTS = False` in Part 4: the saved
file `results/tables/all_results.csv` is loaded instead.

Everything uses the random seed `42`, and the library versions are fixed, so the results are reproducible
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
* Friedman J., Hastie T., Tibshirani R. (2000). Additive logistic regression: a statistical view of boosting. *Annals of Statistics*, 28, 337–407.
* Wolpert D. (1992). Stacked generalization. *Neural Networks*, 5, 241–259.
* Ting K. M., Witten I. H. (1997). Stacking bagged and dagged models. *ICML*.
* Ho T. K. (1998). The random subspace method for constructing decision forests. *IEEE TPAMI*, 20, 832–844.
* Chen T., Guestrin C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
* Ke G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
* Prokhorenkova L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
* Demšar J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30.
* Pedregosa F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
