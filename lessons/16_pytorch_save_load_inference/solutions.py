import torch


def save_model_weights(model, path):
    """Save only model weights; architecture is recreated in code."""
    torch.save(model.state_dict(), path)
    return path


def load_model_weights(model, path, map_location="cpu"):
    """Load weights into an already-instantiated matching architecture."""
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)
    return model


def predict_classes(model, features):
    """Run inference with stable eval-mode behavior."""
    model.eval()
    with torch.no_grad():
        logits = model(features)
        return logits.argmax(dim=1)

