"""Keep provider refusals as ordinary assistant replies."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import ModelRefusalMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage

from octop_harness.middleware.context_usage import record_outbound_request
from octop_harness.middleware.decision import finalize_decision_skill_prompt


def _check_reply(response: ModelResponse) -> ModelResponse:
    """Let the existing model retry policy handle a turn with no usable output."""
    if response.structured_response is not None or len(response.result) != 1:
        return response
    message = response.result[0]
    if not isinstance(message, AIMessage) or message.tool_calls or message.invalid_tool_calls:
        return response
    # Preserve provider-specific outputs such as refusals, audio and native tools.
    if message.additional_kwargs.keys() - {"reasoning_content", "context_usage"}:
        return response
    finish = message.response_metadata.get("finish_reason")
    content = message.content.strip() if isinstance(message.content, str) else message.content
    if not content and (
        finish in ("length", "stop") or (finish is None and message.additional_kwargs.get("reasoning_content"))
    ):
        raise RuntimeError(f"Model returned an empty reply without a tool call (finish_reason={finish})")
    return response


class RefusalPassthroughMiddleware(ModelRefusalMiddleware):
    """Take deepagents' ``ModelRefusalMiddleware`` slot without raising.

    deepagents 0.7.35+ appends ``ModelRefusalMiddleware`` to the main agent,
    which turns a provider refusal into ``ModelRefusalError`` and fails the
    turn. ``create_deep_agent`` replaces middleware by ``name``, so this
    pass-through keeps refusals as the model's reply, as before 0.7.35.
    Subagents still report refusals through the ``task`` tool.

    This slot also sees the fully assembled request, after deepagents has
    rendered skills and applied its provider-specific middleware.
    """

    @property
    def name(self) -> str:
        return "ModelRefusalMiddleware"

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        request = finalize_decision_skill_prompt(request)
        record_outbound_request(request)
        return _check_reply(handler(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        request = finalize_decision_skill_prompt(request)
        record_outbound_request(request)
        return _check_reply(await handler(request))
