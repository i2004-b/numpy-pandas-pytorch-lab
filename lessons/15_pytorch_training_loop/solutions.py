import torch


def train_one_epoch(model, loader, loss_fn, optimizer, device="cpu"):
    """Train for one epoch and return mean loss weighted by batch size."""
    model.to(device)
    model.train()
    total_loss = 0.0
    total_examples = 0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(features)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
    return total_loss / max(total_examples, 1)


def evaluate_accuracy(model, loader, device="cpu"):
    """Evaluate classification accuracy without tracking gradients."""
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.shape[0]
    return correct / max(total, 1)

