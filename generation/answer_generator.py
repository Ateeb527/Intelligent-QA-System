from generation.gemini_client import get_gemini_client, MODEL_NAME
from generation.prompt_templates import SYSTEM_INSTRUCTIONS


def generate_answer(
    question,
    standalone_question,
    retrieved_chunks,
    chat_history,
    api_key
):
    history = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
        for m in (chat_history or [])[-8:]
    )

    blocks = []

    for i, item in enumerate(retrieved_chunks, 1):
        blocks.append(
            f"[Source {i}: filename={item['filename']}; "
            f"page={item['page']}]\n{item['text']}"
        )

    context = "\n\n".join(blocks) or "No relevant context was retrieved."

    prompt = f"""{SYSTEM_INSTRUCTIONS}

RECENT CONVERSATION:
{history or 'No previous conversation.'}

STANDALONE SEARCH QUESTION:
{standalone_question}

CURRENT USER QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
<context>
{context}
</context>

Answer clearly and cite source filenames and page numbers for factual claims.
"""

    client = get_gemini_client(api_key)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text or "The model returned an empty response."