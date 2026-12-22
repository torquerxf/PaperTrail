"""Chat model wrappers."""

from papertrail.llm.chat.base import BaseChatModel
from papertrail.llm.chat.fake import FakeChatModel
from papertrail.llm.chat.openai_compat import OpenAICompatChatModel

__all__ = ["BaseChatModel", "FakeChatModel", "OpenAICompatChatModel"]