
from typing import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END


class DecisionState(TypedDict):
    candidate_answer: str
    label: str
    final_answer: NotRequired[str]
    decision: NotRequired[str]


def choose_route(state: DecisionState) -> str:
    if state["label"] == "SUPPORTED":
        return "approve"

    return "abstain"


def approve(state: DecisionState) -> dict:
    return {
        "decision": "RETURN",
        "final_answer": state["candidate_answer"],
    }


def abstain(state: DecisionState) -> dict:
    return {
        "decision": "ABSTAIN",
        "final_answer": (
            "The answer could not be verified "
            "against the retrieved evidence."
        ),
    }


def build_decision_graph():
    workflow = StateGraph(DecisionState)

    workflow.add_node("approve", approve)
    workflow.add_node("abstain", abstain)

    workflow.add_conditional_edges(
        START,
        choose_route,
        {
            "approve": "approve",
            "abstain": "abstain",
        },
    )

    workflow.add_edge("approve", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()


if __name__ == "__main__":
    graph = build_decision_graph()

    for label in ("SUPPORTED", "UNSUPPORTED", "INVALID"):
        result = graph.invoke({
            "candidate_answer": "Example answer",
            "label": label,
        })

        print(label, "->", result["decision"])
