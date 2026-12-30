"""Shared project configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
TARGET_COLUMN = "Default"
ID_COLUMNS = ["LoanID"]
NUMERIC_FEATURES = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
]
CATEGORICAL_FEATURES = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
]
PRIMARY_METRIC = "average_precision"  # PR-AUC
SCORING = {
    "pr_auc": "average_precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
DATA_PATH = PROJECT_ROOT / "Loan_default.csv"
SPLIT_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "shared_split_indices.npz"
