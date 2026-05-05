from app.domain.memory.memory_guardrails import MemoryGuardrails


def test_salary_amount_is_blocked():
    guardrails = MemoryGuardrails()
    assert guardrails.is_pii_sensitive("salary", "INR 1,200,000") is True


def test_bank_account_number_is_blocked():
    guardrails = MemoryGuardrails()
    assert guardrails.is_pii_sensitive("account", "123456789012") is True


def test_department_engineering_is_allowed():
    guardrails = MemoryGuardrails()
    assert guardrails.is_pii_sensitive("department", "engineering") is False


def test_leave_balance_is_allowed():
    guardrails = MemoryGuardrails()
    assert guardrails.is_pii_sensitive("leave_balance", "12") is False
