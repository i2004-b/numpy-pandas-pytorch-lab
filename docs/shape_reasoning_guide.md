# Shape Reasoning Guide

Shape reasoning is the habit of tracking the structure of data at every boundary.

## NumPy Shapes

Common convention: rows x columns.

```python
X.shape == (n_samples, n_features)
y.shape == (n_samples,)
```

Track axes:

- `axis=0`: down rows, one result per column.
- `axis=1`: across columns, one result per row.

Useful checks:

```python
assert X.ndim == 2
assert X.shape[0] == y.shape[0]
assert X.dtype.kind in {"f", "i"}
```

## DataFrame Shapes

For Pandas, track rows, columns, column names, null counts, and dtypes:

```python
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isna().sum())
```

DataFrame bugs often happen when a merge changes row count unexpectedly or a feature column
silently becomes `object` dtype.

## PyTorch Shapes

Tabular convention:

```python
features.shape == (batch_size, n_features)
labels.shape == (batch_size,)
logits.shape == (batch_size, n_classes)
```

Image conventions:

- NumPy images often use `height x width x channels`.
- PyTorch images usually use `channels x height x width`.
- Batched PyTorch images use `batch_size x channels x height x width`.

## Shape Flow Through A Model

Write expected shapes next to layers:

```python
# x: (batch, 8)
x = self.hidden(x)      # (batch, 16)
x = self.relu(x)        # (batch, 16)
logits = self.out(x)    # (batch, 2)
```

## Debugging Shape Mismatch Errors

Use targeted prints:

```python
print("X", X.shape, X.dtype)
print("batch features", features.shape, features.dtype)
print("logits", logits.shape)
print("labels", labels.shape)
```

Write assertions near boundaries:

```python
assert features.ndim == 2
assert labels.ndim == 1
assert features.shape[0] == labels.shape[0]
```

When a shape mismatch happens, ask:

- Which dimension represents examples?
- Which dimension represents features?
- Did batching add a dimension?
- Did a reduction remove a dimension?
- Did a reshape preserve the total number of elements?
- Are labels class indices or one-hot rows?

