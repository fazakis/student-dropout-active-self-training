"""Unmodified exact-fork DeepSVDD, unsupervised, per outer partition."""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(k, "1")
import sys, json
from pathlib import Path
import numpy as np
import torch
from deepod.models.tabular import DeepSVDD

folder = Path(sys.argv[1]).resolve()
z = np.load(folder / "base.npz")
meta = json.loads((folder / "meta.json").read_text())
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
m = DeepSVDD(
    epochs=100,
    batch_size=64,
    lr=0.001,
    rep_dim=128,
    hidden_dims="100,50",
    act="ReLU",
    bias=False,
    device="cpu",
    verbose=0,
    random_state=meta["estimator_seed"],
)
m.fit(z["O_train"], y=None)
raw_train = np.asarray(m.decision_scores_)
raw_test = np.asarray(m.decision_function(z["O_test"]))
first = m.decision_function(z["O_test"][:8])
other = m.decision_function(
    np.vstack([z["O_test"][:8], np.full((3, z["O_train"].shape[1]), 1000)])
)[:8]
assert np.allclose(first, other, atol=1e-5, rtol=1e-5)
assert (
    np.isfinite(raw_train).all()
    and np.isfinite(raw_test).all()
    and np.ptp(raw_train) > 0
)
s = np.sort(raw_train)


def ecdf(v):
    return (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / (
        2 * len(s)
    )


np.savez_compressed(
    folder / "deepod.npz",
    train=ecdf(raw_train),
    test=ecdf(raw_test),
    raw_train=raw_train,
    raw_test=raw_test,
)
