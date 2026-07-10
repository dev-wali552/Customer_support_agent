from pydantic import BaseModel,Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
class EscalationDecision(BaseModel):
    action: Literal["escalate", "answer"] = Field(
        description="'answer' if the context confidently and fully answers the question, "
                    "'escalate' if the context is missing, irrelevant, or only partially answers it"
    )
    confidence : float = Field(
        description="0.0 to 1.0 — how well the retrieved context answers the question"
    )
    reasoning: str = Field(description="One short sentence explaining the decision")

escalation_template = """You are a triage judge for a customer support AI. You do NOT answer 
the user's question. Your only job is to judge whether the retrieved context below is 
sufficient to answer it confidently.

Rules:
- action = "answer" ONLY if the context directly and fully addresses the question.
- action = "escalate" if the context is missing, vague, partially relevant, or you have 
  any real doubt.
- When in doubt, escalate. A wrong auto-answer is worse than an unnecessary human handoff.
- confidence must reflect the actual match quality — do not default to a middle value.

Retrieved Context:
{context}

User Question:
{question}
"""

escalation_prompt = ChatPromptTemplate.from_template(escalation_template)

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
structured_llm = llm.with_structured_output(EscalationDecision)

async def decide(context: str, question: str) -> EscalationDecision:
    chain = escalation_prompt | structured_llm
    return await chain.ainvoke({"context": context, "question": question})

