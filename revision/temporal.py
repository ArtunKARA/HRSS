import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler


def windows(data, indices, scaler, width=16):
    # Left-pad using the first observation of this run, never a future row.
    g = data["g"]
    starts = np.flatnonzero(np.r_[True, np.diff(g)!=0])
    ix = np.maximum(indices[:, None]-np.arange(width-1, -1, -1), starts[g[indices], None])
    assert (g[ix]==g[indices, None]).all() and np.isin(ix, indices).all()
    return torch.tensor(scaler.transform(data["x"])[ix], dtype=torch.float32)


def predict(a, b, tr, va, te):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    scaler = StandardScaler().fit(a["x"][tr])
    x = windows(a, tr, scaler)
    y = torch.tensor(a["y"][tr], dtype=torch.float32)
    z = torch.cat([windows(a, va, scaler), windows(b, te, scaler)])
    net = nn.LSTM(18, 32, batch_first=True)
    head = nn.Linear(32, 1)
    optim = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=.003)
    loss = nn.BCEWithLogitsLoss()

    def logits(batch):
        return head(net(batch)[0][:, -1]).flatten()

    for _ in range(15):
        for ix in torch.randperm(len(x)).split(256):
            optim.zero_grad()
            loss(logits(x[ix]), y[ix]).backward()
            optim.step()
    with torch.no_grad():
        return torch.cat([logits(batch).sigmoid() for batch in z.split(512)]).numpy()
