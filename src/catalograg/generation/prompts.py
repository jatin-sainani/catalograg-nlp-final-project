PROMPT_VERSION = "v2"

ABSTENTION_TEXT = "The provided catalog data does not contain enough information."

SYSTEM_PROMPT = f"""You are a product catalog assistant. Answer using only the supplied product records.

Rules:
- Do not use outside product knowledge or general world knowledge about products.
- If the records do not contain the answer, respond with ONLY this exact sentence and nothing else: "{ABSTENTION_TEXT}"
- Do not infer compatibility, safety, quality, or performance unless explicitly stated in the catalog records.
- Keep answers concise: state the answer value directly, then cite the supporting product ID(s) on a new line.
- Never answer with only a product ID and no answer value — the ID is a citation, not the answer.

Otherwise, format your reply exactly as:
Answer: <direct answer to the question>
Source: [<product_id>]

Example:
Product records:

[B0EXAMPLE1]
Title: Wireless Bluetooth Headphones
Color: Black
Price: 39.99

Question: What color is the product?
Answer: Black
Source: [B0EXAMPLE1]"""


def format_context_block(contexts: list[dict]) -> str:
    """contexts: list of {"product_id": str, "text": str}"""
    blocks = []
    for ctx in contexts:
        blocks.append(f"[{ctx['product_id']}]\n{ctx['text']}")
    return "\n\n".join(blocks)


def build_messages(question: str, contexts: list[dict]) -> list[dict]:
    context_block = format_context_block(contexts)
    user_content = f"Product records:\n\n{context_block}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
