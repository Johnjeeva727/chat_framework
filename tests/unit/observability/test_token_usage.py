from __future__ import annotations

from app.observability.token_usage import (
    bind_token_usage,
    message_token_count,
    record_llm_token_usage,
    reset_token_usage,
    token_count,
    token_usage_snapshot,
    truncate_if_needed,
    truncate_messages_if_needed,
)


def test_token_usage_snapshot_accumulates_prompt_and_completion_tokens():
    token = bind_token_usage("req-123")
    try:
        record_llm_token_usage(
            operation="generate",
            model_name="gpt-4o-mini",
            messages=[{"role": "user", "content": "Summarize the leave policy"}],
            completion="The leave policy allows annual leave.",
        )
        snapshot = token_usage_snapshot()
    finally:
        reset_token_usage(token)

    assert snapshot["request_id"] == "req-123"
    assert snapshot["prompt_tokens"] > 0
    assert snapshot["completion_tokens"] > 0
    assert snapshot["total_tokens"] == snapshot["prompt_tokens"] + snapshot["completion_tokens"]
    assert snapshot["events"][0]["operation"] == "generate"


def test_token_count_and_truncate_if_needed_share_same_budget_math():
    text = "one two three four five six"

    full_count = token_count(text, model_name="gpt-4o-mini")
    truncated = truncate_if_needed(text, max_tokens=max(1, full_count - 2), model_name="gpt-4o-mini")

    assert token_count(truncated, model_name="gpt-4o-mini") <= max(1, full_count - 2)
    assert token_count(text, model_name="gpt-4o-mini") == full_count


def test_truncate_messages_if_needed_keeps_recent_messages_within_budget():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "alpha beta gamma delta epsilon"},
        {"role": "assistant", "content": "zeta eta theta iota kappa"},
        {"role": "user", "content": "latest follow up question"},
    ]
    budget = message_token_count(
        [messages[0], messages[-2], messages[-1]],
        model_name="gpt-4o-mini",
    )

    trimmed = truncate_messages_if_needed(
        messages,
        max_tokens=budget,
        model_name="gpt-4o-mini",
    )

    assert trimmed[-1]["content"] == "latest follow up question"
    assert message_token_count(trimmed, model_name="gpt-4o-mini") <= budget
