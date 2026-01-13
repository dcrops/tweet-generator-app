# services.py
from __future__ import annotations

from typing import TypedDict, List, Dict, Any

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv(find_dotenv(), override=True)


class TweetState(TypedDict):
    messages: List[BaseMessage]
    iterations: int
    max_iterations: int


def _build_graph():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    generation_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Write a concise, punchy tweet. Max 280 characters."),
            MessagesPlaceholder("messages"),
        ]
    )

    reflection_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Critique the tweet and rewrite an improved version. Keep it under 280 chars."),
            MessagesPlaceholder("messages"),
        ]
    )

    generate_chain = generation_prompt | llm
    reflect_chain = reflection_prompt | llm

    def generate(state: TweetState) -> TweetState:
        ai = generate_chain.invoke({"messages": state["messages"]})
        return {
            **state,
            "messages": state["messages"] + [ai],
            "iterations": state["iterations"] + 1,
        }

    def reflect(state: TweetState) -> TweetState:
        ai = reflect_chain.invoke({"messages": state["messages"]})
        return {**state, "messages": state["messages"] + [ai]}

    def should_continue(state: TweetState):
        return "generate" if state["iterations"] < state["max_iterations"] else END

    builder = StateGraph(TweetState)
    builder.add_node("generate", generate)
    builder.add_node("reflect", reflect)

    builder.set_entry_point("generate")
    builder.add_edge("generate", "reflect")
    builder.add_conditional_edges("reflect", should_continue, {"generate": "generate", END: END})

    return builder.compile()


# Build once so Streamlit reruns don’t rebuild repeatedly
GRAPH = _build_graph()


def run_tweet_loop(topic: str, max_iterations: int = 3) -> Dict[str, Any]:
    """Return final tweet + every intermediate AI message (iterations)."""
    result = GRAPH.invoke(
        {
            "messages": [HumanMessage(content=f"Generate a tweet about: {topic}")],
            "iterations": 0,
            "max_iterations": max_iterations,
        }
    )

    steps: List[str] = []
    for m in result["messages"]:
        if isinstance(m, AIMessage):
            steps.append(m.content)

    return {
        "final": steps[-1] if steps else "",
        "steps": steps,
    }
