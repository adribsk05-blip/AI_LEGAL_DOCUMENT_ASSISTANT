import os
from google import genai
from dotenv import load_dotenv


load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def build_prompt(query, retrieved_chunks):
    """
    Combine the retrieved chunks and the user's question
    into a single prompt for the LLM.
    """

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"]["source"]
        page_start = chunk["metadata"]["page_start"]
        page_end = chunk["metadata"]["page_end"]

        context_parts.append(
            f"[Source {i}: {source}, pages {page_start}-{page_end}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a legal assistant. Answer the user's question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the provided documents."
Always mention which source and page the answer comes from.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

    return prompt


def generate_answer(query, retrieved_chunks):
    """
    Send the query + retrieved context to Gemini and return the answer.
    """

    if not retrieved_chunks:
        return "No relevant documents were found to answer your question."

    prompt = build_prompt(query, retrieved_chunks)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text