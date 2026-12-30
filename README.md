# Loan Default Prediction

This FEE308 Data Mining project compares machine-learning models for predicting loan default and examines which borrower and loan attributes contribute to model predictions.

## Research question

Can we predict whether a borrower will default on a loan from their demographic, financial and loan attributes, and which factors matter most?

## Dataset and attribution

The local file is `Loan_default.csv`, attributed to the [Kaggle Loan Default Prediction Dataset](https://www.kaggle.com/datasets/nikhil1e9/loan-default). The dataset licence is CC0: Public Domain. The collection period, sampling frame and target-label provenance have not been verified. The CSV does not specify currency or the scale convention for every numeric field. Check the dataset licence and metadata before redistribution or submission.

## Project structure

- `notebooks/`: separate Emre and Hamdi notebooks.
- `src/`: shared configuration, preprocessing, CV, training diagnostics and interpretation code.
- `data/processed/`: shared split and CV row indices.
- `results/tables/` and `results/plots/`: saved EDA, CV, fairness, SHAP and evaluation outputs.
- `docs/`: report requirements and methodology notes.

## Installation

From the project root, create and activate `.venv`, then install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In Jupyter, select the registered `Python (.venv) LoanDefaultPrediction` kernel.

## Notebook order

1. `notebooks/EmreGulbas_24040102016_LoanDefault_FEE308_1.ipynb`
2. `notebooks/HamdiKucuk_23040102043_LoanDefault_FEE308_2.ipynb`

The notebooks use saved CV and final-evaluation artifacts in their comparison tables. Do not rerun final test evaluation.

## Shared evaluation protocol

Both paths use the same stratified 80/20 train/test split, seed 42, and the same saved stratified five-fold CV indices on the training partition. Hyperparameter selection and fold-local preprocessing/feature selection use training CV; the final test set was reserved for the previously recorded one-time final evaluation.

## Repository and presentation

- GitHub repository: https://github.com/Emre-Gulbas/DataMining-Project
- Presentation/video: https://www.youtube.com/watch?v=vNApYU7GN4o

The course brief also requires submitting the deliverables to ALMS as one ZIP file, with each team member uploading individually.
