import re

from askaboutproducts.generation.prompts import ABSTENTION_TEXT

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")
_ANSWER_RE = re.compile(r"answer\s*:\s*(.*?)(?:\n\s*source\s*:|$)", re.IGNORECASE | re.DOTALL)
_SOURCE_RE = re.compile(r"\n?\s*source\s*:\s*\[[^\]]*\]\s*", re.IGNORECASE)
_LEADING_LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z ]{0,20}:\s*")
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = _PUNCT_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def parse_answer_value(prediction: str) -> str:
    """Pulls the value out of the "Answer: ... \\nSource: [...]" format the
    prompt asks for. The model doesn't always include the "Answer:" label, so
    as a fallback just strip a trailing "Source: [...]" citation line if
    present; falls back further to the raw text (e.g. for the standalone
    abstention sentence, which uses no template at all)."""
    match = _ANSWER_RE.search(prediction)
    value = match.group(1).strip() if match else _SOURCE_RE.sub("", prediction).strip()
    if not value:
        value = prediction.strip()
    # The model frequently prefixes the bare value with the field name it
    # came from (e.g. "Color: Gray", "Material: Plastic") despite the prompt
    # asking for the value alone, so strip one leading "Label:" if present.
    without_label = _LEADING_LABEL_RE.sub("", value, count=1).strip()
    return without_label or value


def extract_bracketed_tokens(text: str) -> set[str]:
    return {t.strip().upper() for t in _BRACKET_RE.findall(text)}


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_text(prediction) == normalize_text(reference)


def numeric_equality(prediction: str, reference: str, tol: float = 0.01) -> bool | None:
    """Returns None if either string has no parseable number (caller should
    fall back to exact_match/F1 in that case)."""
    pred_num = _extract_number(prediction)
    ref_num = _extract_number(reference)
    if pred_num is None or ref_num is None:
        return None
    return abs(pred_num - ref_num) <= tol


def _extract_number(text: str):
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group()) if match else None


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = {}
    for t in pred_tokens:
        common[t] = min(pred_tokens.count(t), ref_tokens.count(t))
    overlap = sum(common.get(t, 0) for t in set(pred_tokens))
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def is_abstention(prediction: str) -> bool:
    return normalize_text(ABSTENTION_TEXT) in normalize_text(prediction)


def score_answer(prediction: str, reference: str, question_type: str) -> dict:
    if question_type == "unanswerable":
        abstained = is_abstention(prediction)
        return {"abstained": abstained, "correct": abstained}

    if is_abstention(prediction):
        return {"correct": False, "abstained": True, "metric": "unexpected_abstention"}

    answer_value = parse_answer_value(prediction)

    # Comparison references are written as "<title> [<product_id>]" so a
    # correct answer can be recognized either by restating the product name
    # or by citing its product ID (both are valid per the generation prompt).
    ref_ids = extract_bracketed_tokens(reference)
    if ref_ids:
        pred_ids = extract_bracketed_tokens(prediction)
        ref_text = _BRACKET_RE.sub("", reference).strip()
        id_match = bool(ref_ids & pred_ids)
        text_match = exact_match(answer_value, ref_text) or token_f1(answer_value, ref_text) >= 0.5
        return {"correct": id_match or text_match, "metric": "id_or_text_match", "abstained": False}

    numeric = numeric_equality(answer_value, reference)
    if numeric is not None:
        return {"correct": numeric, "metric": "numeric_equality", "abstained": False}

    ref_norm = normalize_text(reference)
    if ref_norm in ("yes", "no"):
        correct = normalize_text(answer_value).startswith(ref_norm)
        return {"correct": correct, "metric": "yes_no", "abstained": False}

    em = exact_match(answer_value, reference)
    f1 = token_f1(answer_value, reference)
    return {"correct": em, "f1": f1, "metric": "exact_match+f1", "abstained": False}
