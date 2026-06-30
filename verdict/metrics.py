"""Vectorised over bootstrap replicates on the leading axis."""
import numpy as np
from scipy.stats import rankdata


def metrics(correct, risk):
    y = np.asarray(correct, float)
    s = np.asarray(risk, float)
    n = y.shape[-1]
    wrong = n - y.sum(-1)
    ranks = rankdata(s, axis=-1)
    u = (ranks * (1-y)).sum(-1) - wrong*(wrong+1)/2
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = u / (wrong*(n-wrong))
    result = {"auc": auc}
    for k in (50, 80):
        take = n*k/100
        boundary = np.sort(s, axis=-1)[..., int(np.ceil(take))-1, None]
        below, tied = s < boundary, s == boundary
        fraction = (take - below.sum(-1)) / tied.sum(-1)
        result[f"acc{k}"] = ((below*y).sum(-1) + fraction*(tied*y).sum(-1))/take
    return result
