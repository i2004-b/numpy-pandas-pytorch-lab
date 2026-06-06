# Matplotlib Cheat Sheet

Figure/axis pattern:

```python
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, y, label="train")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.legend()
fig.tight_layout()
fig.savefig("outputs/loss.png")
```

Useful plots:

```python
ax.hist(df["score"].dropna())
ax.scatter(y_true, y_pred)
ax.bar(class_counts.index, class_counts.values)
ax.imshow(confusion_matrix, cmap="Blues")
```

Common mistakes:

- Plotting without labels.
- Forgetting `fig.tight_layout()`.
- Mixing stateful `plt.*` calls with axis objects.
- Saving blank figures after closing or clearing too early.

