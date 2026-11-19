import os
from google import genai
from dotenv import load_dotenv


# Load environment variables from .env file (e.g. GEMINI_API_KEY)
load_dotenv()

# Create a Gemini client using the API key from the environment
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def build_prompt(query, retrieved_chunks):
    """
    Combine the retrieved chunks and the user's question
    into a single prompt for the LLM.

    This is called "prompt engineering" — how you format the
    context and question matters a lot for the quality of the answer.
    """

    # Format each retrieved chunk with its source and page numbers
    # so the LLM knows where each piece of information came from
    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"]["source"]
        page_start = chunk["metadata"]["page_start"]
        page_end = chunk["metadata"]["page_end"]

        # Label each chunk clearly so the LLM can cite it
        context_parts.append(
            f"[Source {i}: {source}, pages {page_start}-{page_end}]\n"
            f"{chunk['text']}"
        )

    # Join all chunks into a single context block
    context = "\n\n---\n\n".join(context_parts)

    # The final prompt gives the LLM:
    # 1. A role ("you are a legal assistant")
    # 2. A strict instruction to only use the provided context
    # 3. The context itself
    # 4. The user's question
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

    This is the "G" in RAG — the Generation step.
    The LLM reads the retrieved chunks and synthesises a grounded answer.
    """

    # Safety check: if no chunks were retrieved, skip the LLM call entirely
    if not retrieved_chunks:
        return "No relevant documents were found to answer your question."

    # Build the prompt by combining the question and the retrieved context
    prompt = build_prompt(query, retrieved_chunks)

    # Call the Gemini API and get the generated answer
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    # Return just the text of the response
    return response.text
