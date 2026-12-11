"""Validate DH controller-cache readings used in the seven-state contract."""
import math


MAXIMUM_QUERY_AGE_NS = 100_000_000


def validate_controller_cache(cache, reference_ns, *, maximum_query_age_ns=MAXIMUM_QUERY_AGE_NS):
    """Return the reported position after validating causality and provenance.

    The JAKA SDK exposes the controller's cached RS485 register value but not the
    DH device sample timestamp.  This validator therefore accepts a recent,
    causal query while explicitly keeping device freshness unverified.
    """
    if not isinstance(cache, dict):
        raise ValueError("DH controller-cache feedback is missing")
    start = cache.get("query_start_ns")
    end = cache.get("query_end_ns")
    position = cache.get("position_permille")
    if (
        cache.get("source") != "controller_cache"
        or cache.get("valid") is not True
        or cache.get("sdk_result") != 0
        or cache.get("freshness_verified") is not False
        or cache.get("device_sample_ns") is not None
        or cache.get("initialization") != 1
        or type(cache.get("grip")) is not int
        or not 0 <= cache["grip"] <= 3
        or type(position) is not int
        or not 0 <= position <= 1000
        or type(reference_ns) is not int
        or type(start) is not int
        or type(end) is not int
        or not 0 < start <= end <= reference_ns
        or reference_ns - end > maximum_query_age_ns
    ):
        raise ValueError(
            "state7 requires valid, causal, recent DH controller-cache feedback"
        )
    return position


def measured_state7(sample, *, maximum_query_age_ns=100_000_000):
    arm = sample.get('arm_measured_rad')
    if (not isinstance(arm, (list, tuple)) or len(arm) != 6
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in arm)):
        raise ValueError('state7 requires six finite measured arm joints')
    if sample.get('dh_cache_query_valid') is not True:
        raise ValueError('state7 requires validated DH controller-cache feedback')
    cache = sample.get('dh_cached_feedback')
    position = validate_controller_cache(
        cache,
        sample.get('timestamp_ns'),
        maximum_query_age_ns=maximum_query_age_ns,
    )
    return [*arm, position / 1000.0]
