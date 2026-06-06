# Debugging Guide

This repo treats debugging as a first-class skill. Do not just fix the line that errors.
Explain what contract was violated and add a test or assertion that catches the bug.

## Common Drills

NumPy broadcasting error:

- Symptom: operands cannot be broadcast together.
- Check: left shape, right shape, intended alignment.
- Fix: reshape explicitly with `[:, None]`, `[None, :]`, or a clear reduction.

Wrong axis argument:

- Symptom: one statistic per row when you expected one per column.
- Check: `axis=0` reduces rows, `axis=1` reduces columns.

Pandas chained assignment:

- Symptom: warning or mutation not taking effect.
- Fix: use `.loc[row_mask, "column"] = value` or work on `.copy()`.

Pandas merge explosion:

- Symptom: row count grows unexpectedly.
- Check duplicate keys before merge with `value_counts()`.
- Fix: validate merge cardinality with `validate="one_to_one"` or `validate="many_to_one"`.

Missing values break model training:

- Symptom: Scikit-Learn or PyTorch receives NaNs.
- Fix: impute, drop, or add explicit missing indicators before conversion.

Scikit-Learn leakage:

- Symptom: suspiciously high validation metrics.
- Fix: split before fitting preprocessing and use `Pipeline`/`ColumnTransformer`.

PyTorch tensor shape mismatch:

- Symptom: matrix multiplication or loss function error.
- Check: batch shape, feature count, logits shape, labels shape.

PyTorch dtype mismatch:

- Symptom: loss function complains about target dtype.
- Fix: `CrossEntropyLoss` wants class labels as `torch.long`.

PyTorch device mismatch:

- Symptom: tensors on CPU and model on GPU/MPS.
- Fix: move model, features, and labels to the same device.

Forgetting `optimizer.zero_grad()`:

- Symptom: gradients accumulate across batches unintentionally.
- Fix: call `optimizer.zero_grad()` before `loss.backward()`.

Forgetting `model.eval()` or `torch.no_grad()`:

- Symptom: inconsistent inference or unnecessary graph construction.
- Fix: use `model.eval()` and wrap evaluation/inference in `with torch.no_grad():`.

## Debugging Template

1. Reproduce the failure with the smallest command.
2. Print shapes, dtypes, columns, and sample values.
3. State the expected contract.
4. State the actual contract.
5. Fix the boundary where the contract broke.
6. Add a test or assertion.

