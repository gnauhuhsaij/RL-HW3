import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Assignment3-data")
N_CLASSES = 62


# ---------------------------------------------------------------- data
def load_data():
    """Returns list of (images, labels) per client and the test set. Pixels: 1 = white background."""
    train = np.load(os.path.join(DATA_DIR, "train_data.npy"), allow_pickle=True)
    test = np.load(os.path.join(DATA_DIR, "test_data.npy"), allow_pickle=True)[0]
    clients = [(np.asarray(c["images"], np.float32), np.asarray(c["labels"], np.int64)) for c in train]
    return clients, (np.asarray(test["images"], np.float32), np.asarray(test["labels"], np.int64))


def preprocess(x):
    """Invert (ink = 1, background = 0) and flatten to 784."""
    return (1.0 - x).reshape(len(x), -1)


def split_clients(clients, val_frac=0.2, seed=0):
    """Per-client stratification-free 80/20 split; every client keeps >= 1 val and >= 1 train sample."""
    rng = np.random.default_rng(seed)
    out = []
    for x, y in clients:
        idx = rng.permutation(len(y))
        n_val = min(max(1, int(round(val_frac * len(y)))), len(y) - 1)
        v, t = idx[:n_val], idx[n_val:]
        out.append(dict(xtr=x[t], ytr=y[t], xva=x[v], yva=y[v]))
    return out


def laplace_perturb(splits, b, seed=0):
    """X' = X + Lap(0, b) per pixel, applied ONCE to each client's local (train and val) data."""
    if b == 0:
        return splits
    rng = np.random.default_rng(seed)
    return [dict(c, xtr=c["xtr"] + rng.laplace(0, b, c["xtr"].shape).astype(np.float32),
                 xva=c["xva"] + rng.laplace(0, b, c["xva"].shape).astype(np.float32)) for c in splits]


def to_tensors(splits):
    return [dict(xtr=torch.from_numpy(preprocess(c["xtr"])), ytr=torch.from_numpy(c["ytr"]),
                 xva=torch.from_numpy(preprocess(c["xva"])), yva=torch.from_numpy(c["yva"])) for c in splits]


class MLP(nn.Module):
    """2-layer fully connected network, 128 hidden units, ReLU."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, N_CLASSES)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def get_flat(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()]).clone()


def set_flat(model, flat):
    i = 0
    for p in model.parameters():
        p.data.copy_(flat[i:i + p.numel()].view_as(p))
        i += p.numel()


def local_train(flat, x, y, epochs, batch_size, lr, seed):
    """ClientUpdate: E epochs of minibatch SGD starting from the global weights."""
    torch.manual_seed(seed)
    model = MLP()
    set_flat(model, flat)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(y)
    bs = n if batch_size is None else min(batch_size, n)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            F.cross_entropy(model(x[b]), y[b]).backward()
            opt.step()
    return get_flat(model)


def aggregate(flats, weights):
    """Server: weighted average by number of local training samples."""
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    return (torch.stack(flats) * w[:, None]).sum(0)


@torch.no_grad()
def evaluate(flat, x, y):
    model = MLP()
    set_flat(model, flat)
    out = model(x)
    return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()


@torch.no_grad()
def evaluate_clients(flat, data, key):
    """Aggregated metric = sample-weighted over all clients (equivalent to pooling)."""
    x = torch.cat([c["x" + key] for c in data])
    y = torch.cat([c["y" + key] for c in data])
    return evaluate(flat, x, y)


@torch.no_grad()
def per_client_acc(flat, data, key="va"):
    model = MLP()
    set_flat(model, flat)
    return np.array([(model(c["x" + key]).argmax(1) == c["y" + key]).float().mean().item() for c in data])


def n_selected(C, K):
    return max(1, int(round(C * K)))


# ---------------------------------------------------------------- FedAvg (sequential)
def fedavg(data, rounds, C=0.1, m=None, E=1, B=32, lr=0.05, seed=0, track_clients=False, init=None):
    """m overrides C (number of clients per round). Returns final weights and history dict."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    flat = get_flat(MLP()) if init is None else init.clone()
    K = len(data)
    m = n_selected(C, K) if m is None else m
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "selected", "client_acc", "drift"]}
    for r in range(rounds):
        sel = rng.choice(K, m, replace=False)
        new = [local_train(flat, data[k]["xtr"], data[k]["ytr"], E, B, lr, seed * 100003 + r * 1000 + int(k))
               for k in sel]
        hist["drift"].append([(f - flat).norm().item() for f in new])
        flat = aggregate(new, [len(data[k]["ytr"]) for k in sel])
        _log(hist, flat, data, sel, track_clients)
    return flat, hist


def _log(hist, flat, data, sel, track_clients):
    tl, ta = evaluate_clients(flat, data, "tr")
    vl, va = evaluate_clients(flat, data, "va")
    for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tl, ta, vl, va]):
        hist[k].append(v)
    hist["selected"].append(list(map(int, sel)))
    if track_clients:
        hist["client_acc"].append(per_client_acc(flat, data))


def centralized(data, epochs, B=32, lr=0.05, seed=0):
    """Upper-bound baseline: pool all clients' training data (NOT federated)."""
    x = torch.cat([c["xtr"] for c in data]); y = torch.cat([c["ytr"] for c in data])
    torch.manual_seed(seed)
    return local_train(get_flat(MLP()), x, y, epochs, B, lr, seed)


# ---------------------------------------------------------------- FedAvg with Ray actors
def make_actor_class(ray):
    @ray.remote(num_cpus=1)
    class ClientActor:
        """One actor per selected client per round; holds that client's data and trains locally."""
        def __init__(self, client_id, client_data):
            torch.set_num_threads(1)
            self.id = client_id
            self.x, self.y = client_data["xtr"], client_data["ytr"]

        def train(self, flat, E, B, lr, seed):
            t0 = time.time()
            new = local_train(flat, self.x, self.y, E, B, lr, seed)
            return self.id, new, len(self.y), t0, time.time(), os.getpid()
    return ClientActor


def fedavg_ray(ray, data, rounds, m=4, E=1, B=32, lr=0.05, seed=0):
    ClientActor = make_actor_class(ray)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    flat = get_flat(MLP())
    refs = [ray.put(c) for c in data]           # client data lives in the object store
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "selected", "client_acc", "drift", "timeline"]}
    for r in range(rounds):
        sel = rng.choice(len(data), m, replace=False)
        actors = [ClientActor.remote(int(k), refs[k]) for k in sel]   # only the selected clients
        flat_ref = ray.put(flat)
        res = ray.get([a.train.remote(flat_ref, E, B, lr, seed * 100003 + r * 1000 + int(k))
                       for a, k in zip(actors, sel)])
        for a in actors:
            ray.kill(a)                            # free actor memory after the round
        hist["timeline"].append([(r, cid, t0, t1, pid) for cid, _, _, t0, t1, pid in res])
        hist["drift"].append([(f - flat).norm().item() for _, f, _, _, _, _ in res])
        flat = aggregate([f for _, f, _, _, _, _ in res], [n for _, _, n, _, _, _ in res])
        _log(hist, flat, data, sel, False)
    return flat, hist
