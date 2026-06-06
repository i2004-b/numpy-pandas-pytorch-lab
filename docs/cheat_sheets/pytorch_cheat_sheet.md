# PyTorch Cheat Sheet

Tensor basics:

```python
x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
x.shape
x.to(device)
torch.from_numpy(np_array).float()
x.detach().cpu().numpy()
```

Dataset/DataLoader:

```python
class TabularDataset(Dataset):
    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

Training step:

```python
model.train()
optimizer.zero_grad()
logits = model(features)
loss = loss_fn(logits, labels)
loss.backward()
optimizer.step()
```

Evaluation:

```python
model.eval()
with torch.no_grad():
    logits = model(features)
```

Common mistakes:

- Wrong logits/label shape for the loss.
- Labels not `torch.long` for `CrossEntropyLoss`.
- Forgetting `zero_grad`.
- Forgetting `model.eval()` for inference.
- Mixing CPU tensors with GPU/MPS tensors.

