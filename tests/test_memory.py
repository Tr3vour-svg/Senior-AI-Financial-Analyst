from financial_analyst.memory import ConversationMemory


def test_history_text_limits_to_recent_turns():
    m = ConversationMemory(history_turns=2)
    for i in range(4):
        m.add("t", f"q{i}", f"a{i}")
    text = m.history_text("t")
    assert "q3" in text and "q2" in text and "q1" not in text


def test_threads_are_isolated_and_empty_returns_none():
    m = ConversationMemory()
    m.add("a", "qa", "aa")
    assert m.history_text("b") is None
    assert m.messages("b") == []


def test_long_assistant_answers_are_truncated_in_history_but_not_in_messages():
    m = ConversationMemory()
    m.add("t", "q", "x" * 1000)
    assert len(m.history_text("t", assistant_chars=50)) < 120
    assert len(m.messages("t")[1]["content"]) == 1000


def test_bounded_turns_and_threads():
    m = ConversationMemory(max_turns=2, max_threads=2)
    for i in range(5):
        m.add("t1", f"q{i}", "a")
    assert len(m.messages("t1")) == 4  # 2 turns x 2 messages
    m.add("t2", "q", "a")
    m.add("t3", "q", "a")
    assert m.messages("t1") == []  # oldest thread evicted


def test_clear():
    m = ConversationMemory()
    m.add("t", "q", "a")
    assert m.clear("t") is True
    assert m.clear("t") is False
