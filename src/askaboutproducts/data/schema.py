from typing import Optional

from pydantic import BaseModel, Field


class ProductRecord(BaseModel):
    """Normalized product record. Raw values are preserved alongside cleaned ones
    so cleaning decisions (e.g. sentinel-price removal) are always auditable."""

    product_id: str
    locale: str
    category: str

    title: str
    title_raw: str

    brand: Optional[str] = None

    price: Optional[float] = None
    price_raw: Optional[float] = None

    color: Optional[str] = None
    size: Optional[str] = None
    model: Optional[str] = None
    material: Optional[str] = None
    author: Optional[str] = None

    desc: Optional[str] = None
    desc_raw: Optional[str] = None


class ChunkRecord(BaseModel):
    """One retrievable unit. For whole-product chunking, chunk_id == product_id.
    For field-based / fixed-length chunking, chunk_id encodes the sub-part and
    field_names records which product fields contributed the chunk text."""

    chunk_id: str
    product_id: str
    chunking_strategy: str  # "whole_product" | "field_based" | "fixed_length"
    field_names: list[str]
    text: str


class QARecord(BaseModel):
    question_id: str
    question: str
    question_type: str  # attribute_lookup | description_lookup | comparison | multi_constraint | unanswerable
    relevant_product_ids: list[str]
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: str
    supporting_fields: list[str] = Field(default_factory=list)
    difficulty: str = "easy"
    verified: bool = False
