from generation.gemini_client import get_gemini_client, MODEL_NAME


def rewrite_followup(question, chat_history, api_key):
    if not chat_history:
        return question

    history = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
        for m in chat_history[-6:]
    )

    prompt = f"""Rewrite the latest user question as a standalone search query.
Use conversation history only to resolve references such as 'it' or 'that'.
Do not answer. Return only the rewritten question.

CONVERSATION:
{history}

LATEST QUESTION:
{question}
"""

    client = get_gemini_client(api_key)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    rewritten = (response.text or "").strip()

    return rewritten or question