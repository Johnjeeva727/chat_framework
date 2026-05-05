from app.infrastructure.cache.request_cache_policy import RequestCachePolicy


def test_request_cache_policy_bypasses_private_tool_queries():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )

    decision = policy.classify(
        message="What is my leave balance?",
        user_id="user-1",
        org_id="ORG-ENG",
    )

    assert decision.cache_class == "non-cacheable"
    assert decision.cacheable is False
    assert decision.bypass_reason == "user_scoped_tool_bypass"


def test_request_cache_policy_classifies_org_scope_for_shared_policy_queries():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )

    decision = policy.classify(
        message="Show the work from office policy",
        user_id="user-1",
        org_id="ORG-ENG",
    )

    assert decision.cache_class == "org"
    assert decision.cacheable is True
    assert "ORG-ENG" in decision.cache_key


def test_request_cache_policy_reuses_org_cache_for_semantically_similar_policy_queries():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )

    first = policy.classify(
        message="pluxee meal card policy",
        user_id="user-1",
        org_id="ORG-ENG",
    )
    second = policy.classify(
        message="What are the Pluxee meal card guidelines?",
        user_id="user-2",
        org_id="ORG-ENG",
    )
    third = policy.classify(
        message="Show me pluxee meal card rules",
        user_id="user-3",
        org_id="ORG-ENG",
    )

    assert first.cache_class == "org"
    assert second.cache_class == "org"
    assert third.cache_class == "org"
    assert first.cache_key == second.cache_key == third.cache_key


def test_request_cache_policy_uses_distinct_org_cache_keys_for_different_policies():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )

    meal_card = policy.classify(
        message="pluxee meal card policy",
        user_id="user-1",
        org_id="ORG-ENG",
    )
    relocation = policy.classify(
        message="What is the onsite relocation policy?",
        user_id="user-1",
        org_id="ORG-ENG",
    )

    assert meal_card.cache_class == "org"
    assert relocation.cache_class == "org"
    assert meal_card.cache_key != relocation.cache_key


def test_request_cache_policy_bypasses_sensitive_requests():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )

    decision = policy.classify(
        message="Help me reset password with OTP",
        user_id="user-1",
        org_id="ORG-ENG",
    )

    assert decision.cache_class == "non-cacheable"
    assert decision.cacheable is False
    assert decision.bypass_reason == "sensitive_bypass"


def test_request_cache_policy_bypasses_history_reference_question():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )
    decision = policy.classify(
        message="what did i ask you before",
        user_id="user-1",
        org_id="ORG-ENG",
    )
    assert decision.cache_class == "non-cacheable"
    assert decision.cacheable is False
    assert decision.bypass_reason == "history_reference_bypass"


def test_request_cache_policy_bypasses_conversation_summary_request():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )
    decision = policy.classify(
        message="summarize our conversation",
        user_id="user-1",
        org_id="ORG-ENG",
    )
    assert decision.cache_class == "non-cacheable"
    assert decision.cacheable is False
    assert decision.bypass_reason == "history_reference_bypass"


def test_request_cache_policy_bypasses_what_i_asked_before_phrase():
    policy = RequestCachePolicy(
        default_ttl_seconds=900,
        tool_ttl_seconds=300,
        rag_ttl_seconds=900,
    )
    decision = policy.classify(
        message="what i asked before this question",
        user_id="user-1",
        org_id="ORG-ENG",
    )
    assert decision.cache_class == "non-cacheable"
    assert decision.cacheable is False
    assert decision.bypass_reason == "history_reference_bypass"
