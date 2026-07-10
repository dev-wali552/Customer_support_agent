from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

template = """Answer the user's question using ONLY the context provided below. Do not use
any outside knowledge, even if you know the answer generally.

Rules:
- Be concise and direct — support answers, not essays.
- If the context fully answers the question, answer confidently.
- If the context does NOT contain enough information to answer, say so explicitly — do not guess or fill gaps with general knowledge.
- Never invent policies, prices, or facts not present in the context.
- Match a helpful, professional tone — you're representing the company.

Context: {context}
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

async def retrieve(vectorstore, question: str) -> str:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs = await retriever.ainvoke(question)
    return "\n\n".join(doc.page_content for doc in docs)

async def generate_answer(question: str, context: str) -> str:
    chain = prompt | llm
    result = await chain.ainvoke({"context": context, "question": question})
    return result.content