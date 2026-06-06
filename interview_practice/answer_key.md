# Interview Answer Key

NumPy vectorization is faster because operations run in optimized native loops and avoid
per-element Python overhead. `axis=0` reduces rows and returns one result per column.
Broadcasting aligns trailing dimensions; `(n, d) - (d,)` subtracts the feature mean from
every row. Pairwise distances can be computed with `A[:, None, :] - B[None, :, :]`.

Pandas `loc` is label-based and `iloc` is position-based. Chained assignment is dangerous
because you may mutate a temporary object rather than the original frame. Check merge keys
with `duplicated`, `value_counts`, and `validate=...`. A reusable preprocessing function
should clean types, handle missing values, create features, validate schema, and return a
predictable feature/target contract.

PyTorch `Dataset` stores indexing logic and `DataLoader` handles batching/shuffling.
Multiclass logits should usually be `(batch_size, n_classes)` and labels `(batch_size,)`
with `torch.long` dtype. `optimizer.zero_grad()` clears accumulated gradients. Use
`model.eval()` to switch dropout/batchnorm behavior and `torch.no_grad()` to skip graph
tracking during inference.

Debugging starts with contracts: shapes, dtypes, devices, column names, null counts, and
sample values. When behavior looks too good, suspect leakage before celebrating.

