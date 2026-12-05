from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import MessagesState
from pydantic import SecretStr

from graphcore.graph import FlowInput, _build_workflow
from graphcore.summary import Summarization, SummaryConfig


@tool
def read_file(path: str) -> str:
    """Read a file."""
    return path


def _stub(*_: Any, **__: Any) -> Any:
    return lambda state: {}


def _build(llm: Any) -> tuple[Any, Any]:
    """Build a workflow with summarization, and return the model it binds for its turns and the
    model it hands to the summarizer."""
    summary_llms: list[Any] = []

    def summary_fact(llm: Any, *_: Any, **__: Any) -> Any:
        summary_llms.append(llm)
        return lambda state: {}

    _, bound = _build_workflow(
        state_class=MessagesState, input_type=FlowInput, tools_list=[read_file],
        sys_prompt="system", initial_prompt="start", output_key="result", unbound_llm=llm,
        output_schema=None, context_schema=None,
        summarization=Summarization(SummaryConfig(), max_prompt_tokens=1000), monitor=None,
        result_fact=_stub, init_fact=_stub,
        summary_fact=summary_fact,
    )
    return bound, summary_llms[0]


def test_anthropic_summarizer_sends_the_agent_tools():
    # A summary request that resends signed thinking blocks must carry the tools list those
    # blocks were created with, or the API refuses it.
    bound, summary = _build(ChatAnthropic(model_name="claude-opus-5-5", timeout=None, stop=None, api_key=SecretStr("unused")))
    assert summary.kwargs["tools"] == bound.kwargs["tools"]
    assert summary.kwargs["tool_choice"] == {"type": "none"}
