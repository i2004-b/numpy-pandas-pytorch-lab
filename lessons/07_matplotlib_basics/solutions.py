import matplotlib.pyplot as plt


def plot_histogram(values, title="Distribution"):
    """Create a simple distribution plot for feature inspection."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=10)
    ax.set_title(title)
    ax.set_xlabel("value")
    ax.set_ylabel("count")
    fig.tight_layout()
    return fig, ax


def plot_train_val_loss(train_loss, val_loss):
    """Plot training curves to compare optimization and generalization."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_loss, label="train")
    ax.plot(val_loss, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_confusion_matrix(cm, class_names):
    """Visualize class-level errors."""
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig, ax

