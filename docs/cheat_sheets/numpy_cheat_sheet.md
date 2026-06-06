# NumPy Cheat Sheet

Core patterns:

```python
np.array([1, 2, 3])
np.zeros((3, 4))
np.arange(10).reshape(2, 5)
X.mean(axis=0)
X.std(axis=0)
X[:, 0]
X[X[:, 1] > 0]
```

Vectorization:

```python
z = (X - X.mean(axis=0)) / X.std(axis=0)
dist = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
```

Common mistakes:

- Confusing `axis=0` and `axis=1`.
- Accidentally modifying a view.
- Relying on implicit broadcasting without checking shapes.
- Using Python loops where array operations are clearer and faster.

Debugging tips:

```python
print(X.shape, X.dtype)
assert X.ndim == 2
assert not np.isnan(X).any()
```

