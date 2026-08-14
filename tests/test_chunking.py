"""The three chunking strategies compared in Stage 1.

The shared invariant worth protecting is that all three cover every product:
if one silently dropped products, the Stage 1 comparison would not be measuring
chunking at all.
"""
from askaboutproducts.chunking.field_based import build_field_chunks
from askaboutproducts.chunking.fixed_length import build_fixed_length_chunks
from askaboutproducts.chunking.whole_product import (
    build_whole_product_chunks,
    render_whole_product_text,
)


def test_whole_product_uses_product_id_as_chunk_id(products_df):
    chunks = build_whole_product_chunks(products_df)
    assert len(chunks) == len(products_df)
    assert all(c.chunk_id == c.product_id for c in chunks)


def test_whole_product_omits_absent_fields(products_df):
    by_id = {c.product_id: c for c in build_whole_product_chunks(products_df)}
    # P2 has no color, material or description.
    assert "Color:" not in by_id["P2"].text
    assert "Material:" not in by_id["P2"].text
    assert "Description:" not in by_id["P2"].text
    assert "Size: 1.7L" in by_id["P2"].text


def test_whole_product_puts_description_last(products_df):
    text = render_whole_product_text(products_df.iloc[0])
    assert text.splitlines()[-1].startswith("Description:")


def test_field_based_splits_a_full_product_into_three_chunks(products_df):
    chunks = [c for c in build_field_chunks(products_df) if c.product_id == "P1"]
    assert {c.chunk_id for c in chunks} == {
        "P1::title_brand", "P1::specifications", "P1::description",
    }


def test_field_based_omits_empty_sections(products_df):
    # P2 has no description, so it gets title_brand + specifications only.
    chunks = [c for c in build_field_chunks(products_df) if c.product_id == "P2"]
    assert {c.chunk_id for c in chunks} == {"P2::title_brand", "P2::specifications"}


def test_field_based_skips_brand_when_absent(products_df):
    chunk = next(
        c for c in build_field_chunks(products_df) if c.chunk_id == "P3::title_brand"
    )
    assert "Brand:" not in chunk.text
    assert chunk.field_names == ["title"]


def test_fixed_length_chunks_overlap_by_the_requested_amount(products_df, fake_tokenizer):
    chunks = build_fixed_length_chunks(
        products_df.head(1), chunk_size=8, overlap=3, tokenizer=fake_tokenizer
    )
    assert len(chunks) > 1
    for first, second in zip(chunks, chunks[1:]):
        assert first.text.split()[-3:] == second.text.split()[:3]


def test_fixed_length_chunk_ids_are_indexed(products_df, fake_tokenizer):
    chunks = build_fixed_length_chunks(
        products_df.head(1), chunk_size=8, overlap=3, tokenizer=fake_tokenizer
    )
    assert [c.chunk_id for c in chunks] == [f"P1::fixed{i}" for i in range(len(chunks))]


def test_every_strategy_covers_every_product(products_df, fake_tokenizer):
    expected = set(products_df["product_id"])
    strategies = [
        build_whole_product_chunks(products_df),
        build_field_chunks(products_df),
        build_fixed_length_chunks(
            products_df, chunk_size=8, overlap=3, tokenizer=fake_tokenizer
        ),
    ]
    for chunks in strategies:
        assert {c.product_id for c in chunks} == expected
