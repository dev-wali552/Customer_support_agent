from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

class IntentDecision(BaseModel):
    intent: Literal["question", "chit_chat"] = Field(
        description="'question' if answering needs company-specific info, "
                    "'chit_chat' for greetings, thanks, acknowledgments, or small talk"
    )

intent_template = """Classify this message.

- "question" = the user needs company-specific information to get a real answer
- "chit_chat" = greetings, thank-yous, acknowledgments (ok, cool, thanx, lol), or general small talk

Message: {message}
"""
intent_prompt = ChatPromptTemplate.from_template(intent_template)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
structured_llm = llm.with_structured_output(IntentDecision)

async def classify_intent(message: str) -> IntentDecision:
    chain = intent_prompt | structured_llm
    return await chain.ainvoke({"message": message})