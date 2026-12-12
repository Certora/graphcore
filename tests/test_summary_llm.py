from collections.abc import Callable, Sequence

import pytest

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.graph import MessagesState
from pydantic import SecretStr

from graphcore.graph import (
    LLM,
    _NO_TOOL_CALLS_NOTE,
    ChatNodeFunction,
    FlowInput,
    MessagePayloadType,
    _build_workflow,
    get_async_summarizer,
    get_summarizer,
    initial_node,
    tool_result_generator,
)
from graphcore.summary import Summarization, SummaryConfig


@tool
def read_file(path: str) -> str:
    """Read a file."""
    return path


class _RecordingChatModel(FakeMessagesListChatModel):
    """Answers with its responses in order and records each request it gets."""
    requests: list[list[BaseMessage]] = []

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        self.requests.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)

    def bind_tools(
        self,
        tools: Sequence[dict[str, object] | type | Callable | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: object,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self.bind(tools=list(tools), tool_choice=tool_choice)


def _build(unbound_llm: BaseChatModel) -> tuple[LLM, LLM]:
    """Build a workflow with summarization, and return the model it binds for the agent's turns
    and the model it hands to the summarizer."""
    summary_llms: list[LLM] = []

    def summary_fact[ST: MessagesState](
        llm: LLM,
        system_prompt: MessagePayloadType,
        initial_prompt: MessagePayloadType,
        state_type: type[ST],
        context: SummaryConfig[ST],
    ) -> ChatNodeFunction[ST]:
        summary_llms.append(llm)
        return get_summarizer(llm, system_prompt, initial_prompt, state_type, context)

    _, bound = _build_workflow(
        state_class=MessagesState, input_type=FlowInput, tools_list=[read_file],
        sys_prompt="system", initial_prompt="start", output_key="result", unbound_llm=unbound_llm,
        output_schema=None, context_schema=None,
        summarization=Summarization(SummaryConfig(), max_prompt_tokens=1000), monitor=None,
        result_fact=tool_result_generator, init_fact=initial_node,
        summary_fact=summary_fact,
    )
    return bound, summary_llms[0]


def test_summarizer_calls_the_agent_model():
    # The summary request resends the history, signed thinking blocks included. Anthropic accepts
    # them only with the tools they were created with, and the prompt cache hits only if the tools
    # and tool_choice are the same. So the summarizer must get the very model the agent calls.
    anthropic = ChatAnthropic(model_name="claude-opus-5-5", timeout=None, stop=None, api_key=SecretStr("unused"))
    other = _RecordingChatModel(responses=[])
    for unbound in (anthropic, other):
        bound, summary = _build(unbound)
        assert summary is bound


_CALL = {"name": "read_file", "args": {"path": "a.sol"}, "id": "call-2", "type": "tool_call"}

_HISTORY: list[AnyMessage] = [
    SystemMessage(content="system"),
    HumanMessage(content="start"),
    AIMessage(content="", tool_calls=[{**_CALL, "id": "call-1"}]),
    ToolMessage(content="contract A", tool_call_id="call-1"),
]


def _summarize(first_reply: AIMessage, second_reply: AIMessage) -> tuple[dict[str, list[BaseMessage]], _RecordingChatModel]:
    llm = _RecordingChatModel(responses=[first_reply, second_reply], requests=[])
    node = get_summarizer(llm.bind_tools([read_file]), "system", "start", MessagesState, SummaryConfig())
    return node(MessagesState(messages=list(_HISTORY))), llm


@pytest.mark.parametrize("text", ["", "Let me read a.sol first."])
def test_summarizer_refuses_a_tool_call_and_asks_again(text: str):
    # With its tools bound, the model can answer the summary request with a tool call, with or
    # without text. The summarizer then refuses the call and asks again in the same conversation.
    out, llm = _summarize(AIMessage(content=text, tool_calls=[_CALL]), AIMessage(content="the summary"))

    resume = out["messages"][-1]
    assert isinstance(resume, HumanMessage) and "the summary" in resume.text
    assert len(llm.requests) == 2
    retry = llm.requests[1]
    assert retry[:len(llm.requests[0])] == llm.requests[0]
    refusal = retry[-1]
    assert isinstance(refusal, ToolMessage) and refusal.tool_call_id == "call-2"


@pytest.mark.parametrize("second_reply", [
    AIMessage(content="", tool_calls=[{**_CALL, "id": "call-3"}]),
    AIMessage(content="\n"),
])
def test_summarizer_keeps_the_history_without_a_summary(second_reply: AIMessage):
    # A second reply with a tool call or with no text gives no summary, so the node changes nothing.
    out, _ = _summarize(AIMessage(content="", tool_calls=[_CALL]), second_reply)
    assert out == {}


@pytest.mark.asyncio
async def test_async_summarizer_refuses_a_tool_call_and_asks_again():
    llm = _RecordingChatModel(
        responses=[AIMessage(content="", tool_calls=[_CALL]), AIMessage(content="the summary")], requests=[],
    )
    node = get_async_summarizer(llm.bind_tools([read_file]), "system", "start", MessagesState, SummaryConfig())

    out = await node(MessagesState(messages=list(_HISTORY)))

    resume = out["messages"][-1]
    assert isinstance(resume, HumanMessage) and "the summary" in resume.text
    assert len(llm.requests) == 2


class _CustomSummaryConfig(SummaryConfig[MessagesState]):
    def get_summarization_prompt(self, state: MessagesState) -> str:
        return "Summarize your custom state."


@pytest.mark.parametrize("config", [SummaryConfig(), _CustomSummaryConfig()])
def test_summarizer_prompt_tells_model_not_to_call_tools(config: SummaryConfig[MessagesState]):
    # The first summary request tells the model not to call tools, for both the default config
    # and subclasses that override get_summarization_prompt.
    llm = _RecordingChatModel(responses=[AIMessage(content="the summary")], requests=[])
    node = get_summarizer(llm.bind_tools([read_file]), "system", "start", MessagesState, config)

    node(MessagesState(messages=list(_HISTORY)))

    prompt_msg = llm.requests[0][-1]
    assert isinstance(prompt_msg, HumanMessage)
    assert config.get_summarization_prompt(MessagesState(messages=list(_HISTORY))).rstrip() in prompt_msg.text
    assert _NO_TOOL_CALLS_NOTE in prompt_msg.text
