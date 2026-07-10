from typing import Annotated, TypedDict, Sequence, Optional
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

class State(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]
    retrieved_context: Optional[str]  #optional here doesnt mean the key is optional but rather it mean that the value can be str or None. The key is always present in the state dict but the value can be None if no context was retrieved.
    confidence: Optional[float]
    action: Optional[str]  # "answer" or "escalate"