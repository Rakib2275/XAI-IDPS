"""Runtime configuration and response confidence thresholds."""

AUTO_BLOCK_THRESHOLD = 0.95
HUMAN_REVIEW_THRESHOLD = 0.70


def response_tier(confidence: float) -> str:
    """Return the configured response tier for a confidence in [0, 1]."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")
    if confidence >= AUTO_BLOCK_THRESHOLD:
        return "auto"
    if confidence >= HUMAN_REVIEW_THRESHOLD:
        return "human_review"
    return "monitor"
