import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from askaboutproducts.generation.prompts import build_messages
from askaboutproducts.retrieval.base import SearchResult

DEFAULT_GENERATOR_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Generator:
    def __init__(self, model_name: str = DEFAULT_GENERATOR_MODEL):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.device = device

    def generate(self, question: str, contexts: list[dict], max_new_tokens: int = 200) -> str:
        messages = build_messages(question, contexts)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def contexts_from_results(results: list[SearchResult]) -> list[dict]:
    """Merges chunks that belong to the same product (a field-based retriever
    may return several chunks per product, e.g. specifications + description)
    so the generator sees the full evidence for that product in one block,
    while preserving the order in which each product was first retrieved."""
    order: list[str] = []
    texts_by_product: dict[str, list[str]] = {}
    for r in results:
        if r.product_id not in texts_by_product:
            order.append(r.product_id)
            texts_by_product[r.product_id] = []
        if r.text not in texts_by_product[r.product_id]:
            texts_by_product[r.product_id].append(r.text)
    return [{"product_id": pid, "text": "\n".join(texts_by_product[pid])} for pid in order]
