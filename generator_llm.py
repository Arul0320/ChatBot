import os
import openai

OPENAI_API_KEY = os.environ.get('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')
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

def build_prompt(context: str, question: str, max_context_chars: int = 3500) -> str:
    if len(context) > max_context_chars:
        context = context[-max_context_chars:]
    prompt = f"You are a helpful assistant. Use ONLY the provided context to answer the question. If the answer is not contained in the context, say you don't know.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nAnswer concisely and cite context locations where possible."
    return prompt

def answer_with_openai(context: str, question: str, model: str = 'gpt-3.5-turbo', max_tokens: int = 256) -> str:
    prompt = build_prompt(context, question)
    if not OPENAI_API_KEY:
        return "ERROR: OPENAI_API_KEY not set in environment."
    resp = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return resp['choices'][0]['message']['content'].strip()

if __name__ == '__main__':
    ctx = "Sample context: This document states that X is true.\nPage 3: X is proven."
    q = "Is X true?"
    print(answer_with_openai(ctx, q))
