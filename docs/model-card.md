# Model card

**Intended use.** Educational MLOps demonstration using publicly distributed pediatric chest X-ray images. Do not use the model for diagnosis, triage or decisions about patients.

**Model.** ImageNet ResNet18 frozen backbone with a trainable two-class linear head. The preprocessing path converts to grayscale, resizes with PIL bilinear interpolation to 128×128, duplicates grayscale into RGB and normalizes with ImageNet channel statistics. ONNX opset 17 and ONNX Runtime CPU. The predicted score is an uncalibrated softmax value for the PneumoniaMNIST positive class.

**Data protocol.** Use the dataset's published train, validation and test boundaries. Hash decoded pixel arrays to detect exact matches across splits. Keep the official test partition intact. Remove validation rows found in test and training rows found in validation or test. This check does not establish patient-level separation or detect near-duplicate exams. The [results](results.json) record retained counts and aggregate test metrics.

**Selection.** Compare 1 and 8 head epochs on validation AUROC. Fix a threshold on validation before evaluating the selected model on test. The parity check compares logits from PyTorch and ONNX across 16 validation inputs at a tolerance of `atol=rtol=1e-4`.

**Risks and observability.** Small public benchmark, possible latent confounding and no external hospital evaluation. HTTP errors and latency are available immediately. Measure quality when labels are available. Track performance by data source in a governed environment with sample sizes and review procedures. Logs omit uploaded image bytes, filenames, API keys, and per-request scores.

**Release metadata.** See [the manifest](../release/manifest.json) for the threshold, lineage and checksum.
