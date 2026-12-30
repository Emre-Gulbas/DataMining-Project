# Final test evaluation note

The candidate list and hyperparameters were frozen from training-only five-fold CV before test evaluation.
Attempt 1 partially accessed the test set and failed on a CV-manifest field-name error. Attempt 2 partially accessed the test set and failed while plotting because Tk/Tcl was unavailable. Both notes and markers remain preserved.
After explicit user authorization, attempt 3 evaluated all four frozen candidates in one Python process. No model, feature, threshold, or parameter was changed after viewing test results.
Recall and F1 use the fixed 0.5 decision threshold. Test metrics are descriptive and were not used to choose a model.

- Best CV PR-AUC candidate: Emre_HistGradientBoosting_full (0.3227 +/- 0.0068).
- Highest observed test PR-AUC: Emre_HistGradientBoosting_full (0.3173); this does not change the frozen selection.
- Confusion-matrix plot errors: 0.
- Precision-Recall plot errors: 0.

## Candidate results

| Candidate | CV PR-AUC mean +/- std | Test PR-AUC | Test Recall | Test F1 | Test ROC-AUC | Balanced Accuracy | CV minus test PR-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Emre_HistGradientBoosting_full | 0.3227 +/- 0.0068 | 0.3173 | 0.6744 | 0.3392 | 0.7509 | 0.6859 | 0.0054 | 31482 | 13657 | 1931 | 4000 |
| Emre_LogisticRegression_L1_mean_selected | 0.2964 +/- 0.0067 | 0.2954 | 0.6813 | 0.3268 | 0.7407 | 0.6772 | 0.0010 | 30380 | 14759 | 1890 | 4041 |
| Hamdi_DecisionTree_full | 0.2750 +/- 0.0052 | 0.2724 | 0.6169 | 0.3149 | 0.7205 | 0.6573 | 0.0025 | 31493 | 13646 | 2272 | 3659 |
| Hamdi_DecisionTree_mutual_info_selected | 0.2661 +/- 0.0107 | 0.2722 | 0.6227 | 0.3160 | 0.7212 | 0.6590 | -0.0061 | 31386 | 13753 | 2238 | 3693 |

## Error types

False positives are non-defaulting borrowers classified as default. False negatives are defaulting borrowers classified as non-default; these are the missed defaults. Counts are in the confusion matrix columns and plots.

No SHAP analysis or post-test tuning was performed.
