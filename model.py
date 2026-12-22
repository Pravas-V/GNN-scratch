import torch
import torch.nn as nn


class GCNLayer(nn.Module):
    """a single graph convolution layer.

    transforms every node's features with a shared weight matrix, then
    replaces each node's row with a weighted average over itself and its
    neighbours, as given by a normalized adjacency matrix.
    """

    def __init__(self, in_features : int, out_features : int) -> None:
        """
        args:
            in_features: size of each node's input feature vector.
            out_features: size of each node's output feature vector.
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x : torch.Tensor, a_norm : torch.Tensor) -> torch.Tensor:
        """computes a_norm @ (x @ w + b).

        args:
            x: node features, shape (n, in_features).
            a_norm: normalized adjacency with self-loops, shape (n, n).

        returns:
            node features, shape (n, out_features).
        """
        return a_norm @ (self.linear(x))


class GCN(nn.Module):
    """a two-layer graph convolutional network for node classification.

    each layer lets a node see one hop further, so two layers reach a node's
    neighbours and its neighbours' neighbours. the second layer outputs class
    logits directly, with no separate classifier head.
    """

    def __init__(self, in_features : int, hidden_features : int, out_features : int, dropout : float = 0.5):
        """
        args:
            in_features: size of each node's input feature vector.
            hidden_features: embedding size between the two layers.
            out_features: number of classes.
        """
        super().__init__()
        self.layer1 = GCNLayer(in_features, hidden_features)
        self.layer2 = GCNLayer(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x : torch.Tensor, a_norm : torch.Tensor):
        """runs both layers with a relu between them.

        args:
            x: node features, shape (n, in_features).
            a_norm: normalized adjacency with self-loops, shape (n, n).

        returns:
            class logits, shape (n, out_features). no softmax applied.
        """
        x = self.dropout(x)
        x = self.layer1(x, a_norm)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.layer2(x, a_norm)
        return x
    

    



    

        