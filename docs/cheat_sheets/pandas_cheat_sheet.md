# Pandas Cheat Sheet

Core patterns:

```python
df = pd.read_csv("data.csv")
df.head()
df.info()
df["score"].fillna(df["score"].median())
df.loc[df["score"] >= 90, "honor_roll"] = True
df.groupby("city")["score"].agg(["mean", "count"])
df.merge(other, on="student_id", how="left", validate="one_to_one")
```

Common mistakes:

- Chained assignment: `df[df.x > 0]["y"] = 1`.
- Merging without checking duplicate keys.
- Leaving numeric columns as strings.
- Fitting preprocessing before train/test split.

Debugging tips:

```python
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated("id").sum())
```

