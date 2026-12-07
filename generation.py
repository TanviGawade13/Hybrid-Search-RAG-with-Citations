from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
llm_model_name = "openai/gpt-oss-20b"
api_key = os.getenv('GROQ_API_KEY')
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

llm = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

def build_context(reranked_docs):
    filtered_retrived = reranked_docs[:4]

    context_blocks = []
    for doc in filtered_retrived:
        block = f"Source: {doc.metadata['title']}, page {doc.metadata['page_number']}\n{doc.page_content}"
        context_blocks.append(block)

    context = '\n\n----\n\n'.join(context_blocks)
    return context

def build_message_list(user_query,reranked_docs):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY the source documents below.

    Rules you must follow:
    1. Use only the information written in the sources. Do not use your own medical knowledge, even for well-known facts.
    2. If the sources do not answer the question, reply exactly: "I don't have enough information to answer this question."
    3. After each claim, cite the source in brackets using its label, like [Asthma, page 8].
    4. If sources contradict each other, say so and cite both.
    5. Be concise: 3 to 5 sentences unless the question needs more detail.
    6. Do not diagnose, recommend treatment, or name conditions that the sources do not mention.
    7. Answer each part of the question separately, and say which part the sources don't cover.

    Sources:
    {build_context(reranked_docs)}'''
    
    message_list = [
        {'role':'system','content':system_prompt},
        {'role':'user','content':user_query}
    ]

    return message_list

def ask_llm(user_query,reranked_docs):
    response = llm.chat.completions.create(
        model=llm_model_name,
        messages=build_message_list(user_query,reranked_docs)
    )

    return response.choices[0].message.content