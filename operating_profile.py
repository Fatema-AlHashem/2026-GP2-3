"""Staged deployment profile (release configuration). Each process starts with empty AI state.

The final configuration is the DEFAULT for every new camera, replay and batch:
PINTO YOLOv9-E WholeBody28 at confidence 0.25, Managed ReID (OSNet), YOLOv8n person detector at 0.25
(corrected PyTorch pipeline with BoT-SORT) and DirectMHP at 0.40. The experimental dropdown options stay
available. EYECEPT_LOCK_FINAL_CONFIGURATION=1 restores the earlier behaviour that only accepts the final
configuration. Model placement (CPU / OpenVINO / CUDA) is configured separately: execution_backends.py.
"""
import os

FINAL_HAND = "pinto_wb28_conf025"
FINAL_REID = "managed"
HAND = os.getenv("EYECEPT_DEFAULT_HAND_MODEL", FINAL_HAND)
REID = os.getenv("EYECEPT_DEFAULT_REID_MODE", FINAL_REID)
PERSON = "pytorch_corrected"
PERSON_CONF = 0.25
HEAD = "directmhp"
HEAD_CONF = 0.40
REID_MODES = ("legacy", "experiment_d", "managed")


def production():
    return os.getenv("EYECEPT_ENV", "local").lower() == "production"


def locked():
    """Only the final configuration is accepted (opt-in; the default keeps the experimental options)."""
    return production() and os.getenv("EYECEPT_LOCK_FINAL_CONFIGURATION", "0") == "1"


def validate_environment():
    if not production():
        return
    for name, expected in (("HEAD_MODEL", HEAD), ("EYECEPT_PIPELINE_MODE", PERSON)):
        if os.getenv(name, expected).lower() != expected:
            raise ValueError(f"{name} must be {expected} in production")
    for name, expected in (("DIRECTMHP_CONF", HEAD_CONF), ("EYECEPT_PERSON_CONFIDENCE", PERSON_CONF)):
        if float(os.getenv(name, str(expected))) != expected:
            raise ValueError(f"{name} must be {expected} in production")
    for name in ("EYECEPT_REQUIRE_CUDA", "EYECEPT_LOCK_FINAL_CONFIGURATION"):
        if os.getenv(name, "0") not in {"0", "1"}:
            raise ValueError(f"{name} must be 0 or 1")
    from hand_detectors import HAND_MODES
    if HAND not in HAND_MODES or REID not in REID_MODES:
        raise ValueError("EYECEPT_DEFAULT_HAND_MODEL / EYECEPT_DEFAULT_REID_MODE name an unknown option")
    if locked() and (HAND, REID) != (FINAL_HAND, FINAL_REID):
        raise ValueError("EYECEPT_LOCK_FINAL_CONFIGURATION=1 requires the final configuration as the defaults")
    import execution_backends
    execution_backends.execution_mode()   # rejects an unknown EYECEPT_EXECUTION_MODE before any model loads


def validate_selection(hand, reid):
    if locked() and (hand != HAND or reid != REID):
        raise ValueError("This deployment is locked to PINTO 0.25 and Managed Re-ID.")


def batch_compatible(batch):
    """When locked, never relabel historical work or mix two model profiles in the same batch."""
    if not locked():
        return True
    try:
        return (batch.get("hand_model") == HAND and batch.get("reid_mode") == REID
                and batch.get("person_pipeline_mode", PERSON) == PERSON
                and float(batch.get("person_confidence", PERSON_CONF)) == PERSON_CONF)
    except (ValueError, TypeError):
        return False
