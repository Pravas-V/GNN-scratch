import numpy as np

CONTENT_PATH = "data/cora/cora.content"
CITES_PATH = "data/cora/cora.cites"


def load_cora() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """loads cora into features, labels and a normalized adjacency.

    reads cora.content for the node features and labels, cora.cites for the
    edges, then builds a_norm = d^-1/2 (a + i) d^-1/2.

    returns:
        x: node features, shape (2708, 1433), float32.
        y: labels as ints 0..6, shape (2708,), int64.
        a_norm: normalized adjacency with self-loops, shape (2708, 2708), float32.
    """
    ids = []
    features = []
    labels = []

    with open(CONTENT_PATH) as f:
        for line in f:
            fields = line.split()
            ids.append(int(fields[0]))
            features.append([float(v) for v in fields[1:-1]])
            labels.append(fields[-1])

    classes = sorted(set(labels))
    class_to_index = {name : i for i, name in enumerate(classes)}
    id_to_index = {paper_id : row for row, paper_id in enumerate(ids)}

    x = np.array(features, dtype=np.float32)
    y = np.array([class_to_index[name] for name in labels], dtype=np.int64)

    n = len(ids)
    a = np.zeros((n, n), dtype=np.float32)
    with open(CITES_PATH) as f:
        for line in f:
            cited, citing = line.split()
            i = id_to_index[int(cited)]
            j = id_to_index[int(citing)]
            a[i, j] = 1.0
            a[j, i] = 1.0

    a_hat = a + np.eye(n, dtype=np.float32)
    d = a_hat.sum(axis=1)
    s = d ** (-0.5)
    a_norm = s.reshape(-1, 1) * a_hat * s.reshape(1, -1)

    return x, y, a_norm