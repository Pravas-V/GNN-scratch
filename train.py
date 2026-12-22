import torch
import torch.nn as nn
import numpy as np
from data import load_cora
from model import GCN
import copy

TRAIN_PER_CLASS = 20
VAL_SIZE = 500
TEST_SIZE = 1000
HIDDEN_FEATURES = 16
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
EPOCHS = 200

def make_masks(y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """20 labelled nodes per class for train, then 500 val and 1000 test from the rest.

    args:
        y: labels, shape (2708,).

    returns:
        train_mask, val_mask, test_mask: boolean, each shape (2708,).
    """
    n_classes = y.max() + 1

    train_idx = []
    for c in range(n_classes):
        rows = np.where(y == c)[0]
        train_idx.extend(rows[:TRAIN_PER_CLASS])

    train_set = set(train_idx)
    rest = [i for i in range(len(y)) if i not in train_set]
    val_idx = rest[:VAL_SIZE]
    test_idx = rest[VAL_SIZE:VAL_SIZE + TEST_SIZE]

    masks = []
    for idx in (train_idx, val_idx, test_idx):
        mask = torch.zeros(len(y), dtype=torch.bool)
        mask[idx] = True
        masks.append(mask)

    return masks[0], masks[1], masks[2]


def accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """fraction of masked nodes predicted correctly.

    args:
        logits: model output, shape (2708, 7).
        y: labels, shape (2708,).
        mask: boolean, shape (2708,).

    returns:
        accuracy over the masked nodes.
    """
    preds = logits.argmax(dim=1)
    return (preds[mask] == y[mask]).float().mean().item()



def train() -> None:
    """trains the gcn on cora, keeping the best-val weights, then reports test accuracy.

    args:
        none.

    returns:
        none.
    """
    x, y, a_norm = load_cora()
    train_mask, val_mask, test_mask = make_masks(y)

    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    a_norm = torch.from_numpy(a_norm)

    model = GCN(x.shape[1], HIDDEN_FEATURES, int(y.max()) + 1)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    model.eval()
    with torch.no_grad():
        logits = model(x, a_norm)
        loss = criterion(logits[train_mask], y[train_mask])
        print(f"epoch   0  loss {loss.item():.4f}  "
              f"train {accuracy(logits, y, train_mask):.4f}  "
              f"val {accuracy(logits, y, val_mask):.4f}  "
              f"test {accuracy(logits, y, test_mask):.4f}")

    best_val = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, EPOCHS + 1):
        model.train()
        logits = model(x, a_norm)
        loss = criterion(logits[train_mask], y[train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, a_norm)
            train_acc = accuracy(logits, y, train_mask)
            val_acc = accuracy(logits, y, val_mask)

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 10 == 0:
            print(f"epoch {epoch:3d} loss {loss.item():.4f} "
                  f"train {train_acc:.4f} val {val_acc:.4f}")

    print(f"best val {best_val:.4f} at epoch {best_epoch}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x, a_norm)
        print(f"test accuracy : {accuracy(logits, y, test_mask):.4f}")


if __name__ == "__main__":
    train()