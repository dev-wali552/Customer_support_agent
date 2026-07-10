from state import State
from retrieval_node import retrieve, generate_answer
from langgraph.graph import StateGraph, START, END
from escalation_node import decide
from langgraph.checkpoint.memory import MemorySaver

def build_graph(vectorstore):
    async def retrieval_node(state: State) -> dict:
        question = state["messages"][-1].content
        context = await retrieve(vectorstore, question)
        return {"retrieved_context": context}

    async def escalation_node(state: State) -> dict:
        question = state["messages"][-1].content
        decision = await decide(state["retrieved_context"], question)  # fixed order
        return {"action": decision.action, "confidence": decision.confidence}

    async def answer_node(state: State) -> dict:
        question = state["messages"][-1].content
        answer = await generate_answer(question, state["retrieved_context"])
        return {"messages": [("assistant", answer)]}

    async def escalate_node(state: State) -> dict:
        mock_reply = "This has been escalated to our support team — they'll follow up shortly."
        return {"messages": [("assistant", mock_reply)]}

    builder = StateGraph(State)
    builder.add_node("retrieval_node", retrieval_node)
    builder.add_node("escalation_node", escalation_node)
    builder.add_node("answer_node", answer_node)
    builder.add_node("escalate_node", escalate_node)

    builder.add_edge(START, "retrieval_node")
    builder.add_edge("retrieval_node", "escalation_node")
    builder.add_conditional_edges(
        "escalation_node",
        lambda state: "answer_node" if state["action"] == "answer" else "escalate_node",
        {"answer_node": "answer_node", "escalate_node": "escalate_node"}  # explicit map, matches your house style
    )
    builder.add_edge("answer_node", END)
    builder.add_edge("escalate_node", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)