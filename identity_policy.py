"""Pure decision rules for keeping a track's Person ID honest.

No model, camera, gallery storage or I/O lives here: every function takes plain
numbers and returns a decision, so the rules can be unit-tested on their own.
The pipeline supplies the per-person similarity scores (best cosine against
each stored person) and applies the decisions.
"""


def rank(scores, exclude=None):
    """Return ((best_id, best_score), (second_id, second_score)); missing entries are (None, -1.0)."""
    ordered = sorted(((score, person_id) for person_id, score in scores.items() if person_id != exclude),
                     key=lambda item: item[0], reverse=True)
    best = (ordered[0][1], ordered[0][0]) if ordered else (None, -1.0)
    second = (ordered[1][1], ordered[1][0]) if len(ordered) > 1 else (None, -1.0)
    return best, second


def is_strong_match(scores, candidate, min_score, min_margin):
    """A match trustworthy enough to act on from a single batch.

    Requires the candidate to rank first, to clear ``min_score``, and to beat a
    real runner-up by ``min_margin``. With only one known person there is no
    runner-up, so no margin has been demonstrated and the answer is False.
    """
    (best_id, best), (second_id, second) = rank(scores)
    return (candidate is not None and best_id == candidate and best >= min_score
            and second_id is not None and best - second >= min_margin)


def judge_verification(scores, own_id, threshold, margin):
    """Compare a fresh view of an already-identified track with its own identity.

    Returns (verdict, own_score, other_id, other_score) where verdict is
      'healthy'    the track still looks like its identity and nobody else looks closer,
      'strike'     it no longer clears the match threshold, or someone else is clearly closer,
      'ambiguous'  neither; no conclusion is drawn from this view.
    """
    own = scores.get(own_id, -1.0)
    (other_id, other), _ = rank(scores, exclude=own_id)
    if own >= threshold and own >= other:
        verdict = 'healthy'
    elif own < threshold or other >= own + margin:
        verdict = 'strike'
    else:
        verdict = 'ambiguous'
    return verdict, own, other_id, other


def may_learn(own, other, min_score, min_margin, duplicate_score):
    """Whether a verified view is distinct and unambiguous enough to add to the gallery."""
    return min_score <= own < duplicate_score and own - other >= min_margin


def trim_gallery(vectors, capacity):
    """Keep the first stored view (the identity's origin) plus the most recent ones."""
    if len(vectors) <= capacity:
        return vectors
    return vectors[:1] + vectors[1:][-(capacity - 1):]
