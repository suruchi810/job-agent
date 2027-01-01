"""Which LLM to use, and what to do when its free daily limit is finished.

On Groq's free plan each model has its own daily limit. When one is used up, we move to the next.
"""
import re
import time

from openai import RateLimitError

# Free models change over time: check console.groq.com/docs/models
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
MINUTE_LIMIT_WAITS = 3    # how many times to wait when the short per-minute limit is reached
REST_SECONDS = 15 * 60  # after a daily limit, leave the model alone for this long

_resting_until = {}  # model -> time when we may try it again


class DailyLimitError(Exception):
    """Every model has used its free daily limit. The message is shown to the user."""


def _seconds_to_wait(error):
    """Groq's message says how long: 'try again in 592.5ms', 'in 7.2s' or 'in 1m3s'."""
    found = re.search(r"try again in (?:(\d+)m)?(?:([\d.]+)(ms|s))?", str(error))
    if not found:
        return 10
    minutes, number, unit = found.groups()
    seconds = float(number or 0) / (1000 if unit == "ms" else 1)
    return min(int(minutes or 0) * 60 + seconds + 1, 65)


def _call_and_wait(call, model):
    """Run call(model). If the per-minute limit is reached, wait and try again."""
    for attempt in range(MINUTE_LIMIT_WAITS + 1):
        try:
            return call(model)
        except RateLimitError as error:
            if "per day" in str(error) or attempt == MINUTE_LIMIT_WAITS:
                raise
            time.sleep(_seconds_to_wait(error))


def call_with_fallback(first_choice, call):
    """Run call(model) with the chosen model. If its daily limit is finished, try the others."""
    for model in [first_choice, *(m for m in MODELS if m != first_choice)]:
        if _resting_until.get(model, 0) > time.time():
            continue
        try:
            return _call_and_wait(call, model)
        except RateLimitError as error:
            if "per day" not in str(error):  # a short per-minute limit, not the daily one
                raise
            print(f"Daily limit finished for {model}, trying the next model.")
            _resting_until[model] = time.time() + REST_SECONDS
    raise DailyLimitError("The free daily Groq limit is finished for all models. Please try again in 15 minutes or later.")
