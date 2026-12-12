import pytest

from app.modules.chat.domain.conversation import ChatMessage, Conversation, ConversationLimits
from app.shared.domain.errors import DomainError

LIMITS = ConversationLimits(max_messages=3, max_input_chars=20)


def test_history_and_prompt() -> None:
    conversation = Conversation.start(
        [ChatMessage("user", "hi"), ChatMessage("assistant", "hello"), ChatMessage("user", "bye")],
        LIMITS,
    )
    assert conversation.prompt == "bye"
    assert [m.content for m in conversation.history] == ["hi", "hello"]


@pytest.mark.parametrize(
    ("messages", "fragment"),
    [
        ([], "no messages"),
        ([ChatMessage("assistant", "hi")], "last message"),
        ([ChatMessage("user", "  ")], "empty"),
    ],
)
def test_invalid_conversations(messages: list[ChatMessage], fragment: str) -> None:
    with pytest.raises(DomainError, match=fragment) as error:
        Conversation.start(messages, LIMITS)
    assert error.value.code == "CHAT_CONVERSATION_INVALID"
    assert error.value.kind == "validation"


@pytest.mark.parametrize(
    "messages",
    [
        [ChatMessage("user", "a")] * 4,  # too many messages
        [ChatMessage("user", "x" * 21)],  # too many characters
    ],
)
def test_limits(messages: list[ChatMessage]) -> None:
    with pytest.raises(DomainError) as error:
        Conversation.start(messages, LIMITS)
    assert error.value.code == "CHAT_INPUT_TOO_LARGE"
    assert error.value.kind == "payload_too_large"
