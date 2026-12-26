# 14. Evaluation Metrics
With TP/FP/FN per class:
* **Accuracy** = correct predictions / all predictions.
* **Precision** = TP / (TP + FP); **Recall** = TP / (TP + FN); **F1** = 2PR / (P + R).
* **Macro average** – unweighted mean over classes (treats rare classes equally); **weighted average** – weighted by class support.
* **Confusion matrix** – rows true class, columns predicted class; shows which diseases are confused.
* **Efficiency** – number of parameters, saved model size (MB, without optimizer state) and mean single-image inference time (ms) on the evaluating machine.
Model selection uses a configurable metric (default test macro-F1). Test data is used once, after training decisions are made on the validation set.
