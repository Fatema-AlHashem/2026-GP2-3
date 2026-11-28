"""Supervised behavioural learner: L2-regularised logistic regression in plain NumPy.

Selected in Stage 4B.4 (development data) because it has no cold-start inversion, learns from few operator labels, is
small and its weights can be inspected. The model learns from NUMERIC BEHAVIOURAL FEATURES only: no identity, camera,
time-of-day or alert id is ever a model input, so it cannot memorise individuals or previously reviewed alerts.

Training data  : operator feedback 'confirmed' (1) and 'behavioral_false_positive' (0). 'uncertain' and
                 'detection_error' are never passed in.
Pre-processing : median imputation of missing values, standardisation, clipping to +-8 SD (fitted on training data).
Validation     : repeated cross-validation, grouped by person where possible -> out-of-fold scores, ROC-AUC.
Operating rule : derived from the operator's labels only (rank based, no fixed score threshold):
                   score below the 5th percentile of the out-of-fold scores of CONFIRMED alerts   -> potentially harmless
                   score above the 95th percentile of the out-of-fold scores of HARMLESS alerts   -> potentially concerning
                   otherwise                                                                        -> insufficient evidence
The score is NOT a probability of theft or intent and is never shown as a number to the operator.
"""
import warnings

import numpy as np

HARMLESS, CONCERNING, INSUFFICIENT = 'potentially_harmless', 'potentially_concerning', 'insufficient_evidence'


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class Preprocessor:
    def fit(self, X):
        X = np.asarray(X, float)
        with warnings.catch_warnings():                 # a feature that is missing everywhere is simply unused
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X), X, self.med)
        self.mu = Xi.mean(axis=0)
        sd = Xi.std(axis=0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        return self

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Xi = np.where(np.isfinite(X), X, self.med)
        return np.clip((Xi - self.mu) / self.sd, -8.0, 8.0)


def fit_logreg(X, y, C=1.0, max_iter=60, tol=1e-7):
    """Class-balanced, L2-regularised logistic regression (Newton's method). Returns (weights, intercept)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    pos, neg = y.sum(), n - y.sum()
    if pos == 0 or neg == 0:
        raise ValueError('both classes are required')
    sw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
    Xb = np.hstack([X, np.ones((n, 1))])
    lam = np.r_[np.full(d, 1.0 / C), 0.0]          # intercept is not penalised
    w = np.zeros(d + 1)

    def objective(v):
        z = Xb @ v
        return float(np.sum(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * np.sum(lam * v * v))

    f = objective(w)
    for _ in range(max_iter):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (sw * (p - y)) + lam * w
        H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb + np.diag(lam) + 1e-8 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-4:
            cand = w - t * step
            fc = objective(cand)
            if fc <= f:
                break
            t *= 0.5
        else:
            break
        done = f - fc < tol * max(1.0, abs(f))
        w, f = cand, fc
        if done:
            break
    return w[:-1], float(w[-1])


def roc_auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    i = 0
    sorted_s = s[order]
    while i < len(s):                                   # average ranks for ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _folds(y, groups, k, rng, strict=False):
    """Assign samples to k folds. Whole groups stay together when there are enough groups, and ALWAYS when
    strict is set (related samples, e.g. neighbouring samples of one interaction, are never split)."""
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    uniq = np.unique(groups)
    fold = np.zeros(len(y), int)
    if strict or len(uniq) >= 2 * k:
        load = np.zeros((k, 2))
        for g in rng.permutation(uniq):
            m = groups == g
            c = np.array([np.sum(y[m] == 0), np.sum(y[m] == 1)], float)
            major = int(c[1] >= c[0])
            j = int(np.lexsort((load.sum(axis=1), load[:, major]))[0])
            fold[m] = j
            load[j] += c
        return fold, True
    for cls in (0, 1):                                  # every sample is its own interaction: stratify by sample
        idx = rng.permutation(np.flatnonzero(y == cls))
        fold[idx] = np.arange(len(idx)) % k
    return fold, False


def group_summary(y, groups):
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    return {'groups': int(len(np.unique(groups))),
            'groups_with_positive': int(len(np.unique(groups[y == 1]))),
            'groups_with_negative': int(len(np.unique(groups[y == 0])))}


def cross_validate(X, y, groups, C=1.0, repeats=3, seed=0, strict_groups=False, min_groups=0):
    """Out-of-fold scores averaged over repeats. Returns (oof, info).

    strict_groups: folds are built from whole groups only. If there are too few independent groups to do that
    (fewer than min_groups, or fewer than 2 groups containing each class), NO score is produced: oof is None and
    info['result'] is 'insufficient_independent_groups'. Sample-level folds are never used as a substitute."""
    X = np.asarray(X, float)
    y = np.asarray(y).astype(int)
    info = group_summary(y, groups)
    if strict_groups:
        if (info['groups'] < max(min_groups, 4) or info['groups_with_positive'] < 2
                or info['groups_with_negative'] < 2):
            return None, dict(info, grouping='group', result='insufficient_independent_groups')
        k = int(min(5, info['groups']))
    else:
        k = int(max(2, min(5, y.sum(), (1 - y).sum())))
    total, count, grouped = np.zeros(len(y)), np.zeros(len(y)), False
    for r in range(repeats):
        fold, grouped = _folds(y, groups, k, np.random.default_rng(seed + r), strict=strict_groups)
        for j in range(k):
            te = fold == j
            tr = ~te
            if te.sum() == 0 or len(set(y[tr])) < 2:
                continue
            prep = Preprocessor().fit(X[tr])
            w, b = fit_logreg(prep.transform(X[tr]), y[tr], C)
            total[te] += _sigmoid(prep.transform(X[te]) @ w + b)
            count[te] += 1
    with np.errstate(invalid='ignore'):
        oof = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return oof, dict(info, grouping='group' if grouped else 'sample', folds=k, repeats=repeats, result='ok')


def thresholds_from_oof(y, oof):
    y = np.asarray(y).astype(int)
    ok = np.isfinite(oof)
    low = float(np.percentile(oof[ok & (y == 1)], 5))       # 95% of confirmed alerts score above this
    high = float(np.percentile(oof[ok & (y == 0)], 95))     # 95% of harmless alerts score below this
    if low > high:                                          # classes separate: one boundary in the gap
        low = high = (low + high) / 2.0
    return {'harmless_below': low, 'concerning_above': high}


def train(rows, feature_names, C=1.0, min_cv_auc=0.6, seed=0, strict_groups=False, min_groups=0):
    """rows: list of dicts {features: {name: value}, label: 0/1, group: str, alert_id: int}.

    Returns a JSON-serialisable model dict; model['accepted'] says whether it passed the quality gate.
    model['validation'] records how the cross-validation was grouped. With strict_groups and too few independent
    groups the model is NOT accepted and has no validation score (see cross_validate).
    """
    X = np.array([[_num(r['features'].get(f)) for f in feature_names] for r in rows], float)
    y = np.array([int(r['label']) for r in rows])
    groups = [r.get('group') or f"a{r.get('alert_id')}" for r in rows]
    oof, info = cross_validate(X, y, groups, C, seed=seed, strict_groups=strict_groups, min_groups=min_groups)
    auc = roc_auc(y, oof) if oof is not None else None
    prep = Preprocessor().fit(X)
    w, b = fit_logreg(prep.transform(X), y, C)
    order = np.argsort(-np.abs(w))[:8]
    model = {
        'features': list(feature_names), 'median': prep.med.tolist(), 'mean': prep.mu.tolist(), 'sd': prep.sd.tolist(),
        'weights': w.tolist(), 'intercept': b, 'C': C,
        'n_confirmed': int(y.sum()), 'n_harmless': int((1 - y).sum()),
        'cv_auc': auc, 'cv_grouped_by_person': bool(info.get('grouping') == 'group' and not strict_groups),
        'cv_repeats': 3, 'validation': info,
        'thresholds': thresholds_from_oof(y, oof) if auc is not None else None,
        'top_features': [{'name': feature_names[i], 'weight': round(float(w[i]), 3)} for i in order],
        'training_alert_ids': [r.get('alert_id') for r in rows],
        'training_labels': {str(r.get('alert_id')): int(r['label']) for r in rows},
        'accepted': bool(auc is not None and auc >= min_cv_auc),
        'gate': {'min_cv_auc': min_cv_auc},
    }
    return model


def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def score(model, features):
    """Model score in (0, 1) for one feature dict (higher = more similar to operator-confirmed alerts)."""
    x = np.array([[_num(features.get(f)) for f in model['features']]], float)
    med, mu, sd = (np.asarray(model[k], float) for k in ('median', 'mean', 'sd'))
    xi = np.where(np.isfinite(x), x, med)
    z = np.clip((xi - mu) / sd, -8.0, 8.0)
    return float(_sigmoid(z @ np.asarray(model['weights'], float) + model['intercept'])[0])


def outcome(model, s):
    th = model.get('thresholds') or {}
    if not th:
        return INSUFFICIENT
    if s < th['harmless_below']:
        return HARMLESS
    if s > th['concerning_above']:
        return CONCERNING
    return INSUFFICIENT
