from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
model = "openai/gpt-oss-20b"
llm = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url="https://api.groq.com/openai/v1"
)

from retrival import retrived_ensemble

filtered_retrived = retrived_ensemble[:4]

context_blocks = []
for doc in filtered_retrived:
    block = f'Source: {doc.metadata['title']}, page {doc.metadata['page_number']}\n{doc.page_content}'
    context_blocks.append(block)


context = '\n\n----\n\n'.join(context_blocks)

user_query = "my lips and fingers look bluish when I'm unwell"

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
{context}'''

message_list = [
    {'role':'system','content':system_prompt},
    {'role':'user','content':user_query}
]

response = llm.chat.completions.create(
    model=model,
    messages=message_list
)

print(context)
print('Response')
print(response.choices[0].message.content)