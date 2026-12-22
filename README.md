# gnn-scratch

a graph convolutional network built on top of pytorch, with the gcn layer written by hand
(no pytorch geometric). node classification on the cora citation network.

based on [semi-supervised classification with graph convolutional networks](https://arxiv.org/abs/1609.02907),
kipf & welling, iclr 2017.

## the idea

a cnn assumes a grid and a transformer assumes a sequence. a lot of data is neither:
molecules, road maps, citation networks, proteins. a gnn works on whatever graph you give it.

one layer, where `a_norm` is the graph and `w` is the only learned part:

```
h = relu(a_norm @ x @ w)
```

`a_norm @ ...` replaces each node's row with a weighted average over itself and its
neighbours. stack two layers and a node sees neighbours one and two edges away.

## the data

cora: 2708 machine learning papers, 5429 citations between them, 7 topics.

| | shape | what it is |
|---|---|---|
| `x` | (2708, 1433) | 0/1 flags for which of 1433 words appear in the paper |
| `y` | (2708,) | the paper's topic, 0..6 |
| `a_norm` | (2708, 2708) | normalized adjacency with self-loops |

`a_norm = d^-1/2 (a + i) d^-1/2`, so each edge is weighted by `1 / sqrt(deg(i) * deg(j))`.
the self-loops keep a node's own features in the sum. the degree scaling stops
well-connected nodes from drowning out lonely ones, and keeps the scale steady across layers.

download: [cora.content](https://raw.githubusercontent.com/tkipf/keras-gcn/master/kegra/data/cora/cora.content)
and [cora.cites](https://raw.githubusercontent.com/tkipf/keras-gcn/master/kegra/data/cora/cora.cites),
into `data/cora/`.

## files

- `data.py` — parses both files, builds `a_norm`
- `model.py` — `GCNLayer` and `GCN`
- `train.py` — masks, accuracy, training loop

## worth knowing

**the whole graph goes through the model every epoch.** there is no mini-batching. one
forward pass, all 2708 nodes, every time. the graph is small enough that this is fine, and
splitting it into batches would mean cutting edges.

**the split is done with masks, not separate arrays.** normally you'd put train and test
rows in different tensors. you can't here: pull 1000 nodes out and you cut all their
citations, and the graph falls apart. so every node stays in `x` and `a_norm`, and the
split is just three boolean arrays of shape (2708,) saying which rows each set owns.
the loss is computed on `logits[train_mask]` only.

**only 140 nodes are labelled for training**, 20 per class, then 500 for val and 1000 for
test. that's the standard cora setup, and the point of the benchmark: can the graph make
up for almost no labels.

**the unlabelled nodes still help.** their features flow into their neighbours through
`a_norm` every forward pass. only their labels are withheld. this is called the
transductive setting: test features are seen during training, test labels never are. it
isn't leakage, because the features aren't the answer, but it does make the task easier
than a normal train/test split.

**val and test are both held out, but used differently.** val is the one you look at and
react to: when to stop, what dropout, how many hidden units. test gets looked at once, at
the end. tuning on a set means fitting to it, so if the two were the same set the final
number would be optimistically wrong.

**the split is chosen in file order**, the first 20 of each class, with no shuffling.

**no seed is set**, so two runs start from different random weights. a difference of a
point or two between runs is noise, not a result.

**`a_norm` is built once, in numpy, before training.** it never changes and needs no
gradient, so it stays out of the autograd graph entirely. the only learned things in the
whole model are the two weight matrices.

**it's stored as a dense (2708, 2708) matrix.** the proper way is an edge list of shape
(2, 5429) with a scatter-add, which is far cheaper, but at this size the dense matrix is
7m floats and a plain `@` handles it. the sparse version is the upgrade when the graph
stops fitting in memory.

**two layers, because each layer is one hop.** going deeper makes every node's embedding
drift towards the same blur, which is called over-smoothing.

## results

| run | hidden | lr | weight decay | epochs | dropout | best val | test |
|---|---|---|---|---|---|---|---|
| 1 | 50 | 0.05 | 0.1 | 500 | — | 0.792 | 0.7220 |
| 2 | 50 | 0.05 | 0.1 | 500 | 0.5 | 0.784 | 0.7060 |
| 3 | 16 | 0.01 | 5e-4 | 200 | 0.5 | 0.812 | 0.7610 |
| 4 | 16 | 0.01 | 5e-4 | 200 | 0.5 + best-val checkpoint | 0.802 | **0.7790** |

## findings

- **140 labels is nothing, and the model overfits immediately.** train accuracy reached
  1.0000 by epoch 40 in every run, against 23k parameters at hidden 16 and 72k at hidden 50.
  you spot this from the train/val gap, which is why both get printed.
- **dropout alone didn't help** (run 2, 0.7060). with lr 0.05 over 500 epochs the model
  memorizes the 140 training nodes anyway. the learning rate and epoch count were the real
  problem.
- **the hyperparameters mattered most**: dropping to hidden 16, lr 0.01, weight decay 5e-4
  and 200 epochs was worth +5.5 points on its own.
- **keeping the best-val weights helped too.** val peaked around epoch 25-40
  and slid for the rest of training, so the last epoch is not the model you want. some of
  that 1.8 is noise, since no seed is set.

## credits

- **method**: [semi-supervised classification with graph convolutional networks](https://arxiv.org/abs/1609.02907),
  kipf & welling, iclr 2017.
- **dataset**: the cora citation network, from
  [linqs](https://linqs.soe.ucsc.edu/data) at uc santa cruz. the copy used here is the one
  in [tkipf/keras-gcn](https://github.com/tkipf/keras-gcn).
- **claude** (anthropic), for guiding the build, debugging along the way and editing the README.
