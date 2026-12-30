# Final test evaluation attempt

The four candidate models and their parameters were frozen from training-only CV before this attempt. All candidate pipelines were fit on the training partition. The one permitted test-evaluation process then produced the first candidate prediction and computed its confusion matrix in memory. Before the test metrics could be written, reporting code looked up `pr_auc_mean` while the frozen manifest column was named `cv_pr_auc_mean`, causing a `KeyError`.

No `final_test_results.csv`, confusion-matrix plot, or precision-recall plot was saved. No test score was displayed and no model, feature, threshold, or parameter was changed after the attempt. The one-shot marker remains in place, so this workspace will not repeat the test evaluation. A retry requires explicit authorization because the test set has already been used once for inference.
