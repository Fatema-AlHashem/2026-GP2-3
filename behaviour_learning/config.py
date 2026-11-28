"""Settings of the behavioural learning layer (advisory only; never changes threat levels or alerts).

Environment variables (read once at start):
  EYECEPT_BEHAVIOUR_LEARNING   advisory (default) | shadow | off
        advisory : features, feedback, training, assessments are stored AND shown to the operator
        shadow   : everything is stored and logged, but assessments are not displayed
        off      : the layer does nothing; Eyecept behaves exactly as before
  EYECEPT_BEHAVIOUR_POSE       1 (default) | 0   optional body-pose worker (wrists, shoulders, body orientation)
  EYECEPT_BEHAVIOUR_REPLAY_LOG path of a JSON-lines file. Only when set, MP4 replay / batch runs also compute
                               behavioural records and append them to that file (never to the operational database).
"""
import os

MODE = os.getenv('EYECEPT_BEHAVIOUR_LEARNING', 'advisory').strip().lower()
if MODE not in ('advisory', 'shadow', 'off'):
    MODE = 'advisory'
POSE_ENABLED = os.getenv('EYECEPT_BEHAVIOUR_POSE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
REPLAY_LOG = os.getenv('EYECEPT_BEHAVIOUR_REPLAY_LOG', '').strip() or None

FEATURE_SCHEMA = 'eyecept-bl-2'   # records and models of another schema are never mixed
# Level 3 behaviour is local to one tracked body, so confirmed LOCAL hand ownership is required. A confirmed
# persistent ReID identity is recorded separately; set this to 1 to require it as well.
L3_REQUIRE_CONFIRMED_IDENTITY = os.getenv('EYECEPT_BEHAVIOUR_L3_REQUIRE_IDENTITY', '0').strip().lower() in (
    '1', 'true', 'yes', 'on')

# --- supervised learning (logistic regression, periodic retraining) -------------------------------------
MIN_LABELS = 20            # reviewed, usable alerts needed before a model is trained (per level)
MIN_PER_CLASS = 5          # ... with at least this many Confirmed and this many Behavioral False Positives
RETRAIN_EVERY = 5          # retrain after this many new usable labels (or any changed label)
MIN_CV_AUC = 0.60          # a newly trained model replaces the active one only if its cross-validated
                           # ROC-AUC reaches this value (otherwise the previous model is kept)
LR_C = 1.0                 # inverse L2 regularisation strength (as in the Stage 4B.4 experiments)
TRAINING_SOURCES = ('live',)   # demo / replay records are never mixed into production training

# --- Level 3 assessment timing ---------------------------------------------------------------------------
POST_ALERT_SECONDS = 1.0   # behaviour is observed for this long after the alarm before the assessment
PENDING_TIMEOUT_S = 6.0    # wall-clock limit; after it the event is assessed with what exists or marked unavailable
BUFFER_SECONDS = 12.0      # rolling numeric buffer per stream
GRAY_SECONDS = 4.0         # small grey frames kept for optical flow (never written to disk)
GRAY_WIDTH = 320
GRAY_INTERVAL_S = 0.09     # ~10 Hz, as in the experiments

# --- reach anticipation (self-supervised, recorded with the incident; never raises or changes an alert) ---
REACH_SAMPLE_INTERVAL_S = 0.25
REACH_HORIZON_S = 1.0          # a sample is positive if a hand entered the protected region within this time
REACH_NEGATIVE_AFTER_S = 2.0   # ... and negative if none entered for this long
REACH_MIN_POS = 20
REACH_MIN_NEG = 40
REACH_MIN_CV_AUC = 0.65
REACH_GROUP_GAP_S = 5.0        # samples closer than this on one stream belong to the same interaction episode
REACH_MIN_GROUPS = 10          # independent episodes needed before the model may be validated at all
REACH_MIN_POS_GROUPS = 5       # ... of which at least this many contain a reach
REACH_MAX_NEG_ROWS = 4000

# --- pose worker --------------------------------------------------------------------------------------------
POSE_MAX_HZ = 4.0
POSE_MAX_PERSONS = 2
POSE_MAX_AGE_S = 0.6
