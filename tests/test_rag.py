from app.rag.chunking import chunk_documents, fixed_chunks, heading_chunks, packed_chunks
from app.rag.loaders import Document, load_documents

DOC = Document(source="policy.md", title="Policy",
               text="# Policy\n\n## Returns\nReturns are accepted within 15 days.\n\n## Shipping\nShipping is free.")


def test_loads_markdown_pdf_and_catalog(settings):
    docs = load_documents(settings.docs_dir)
    sources = {d.source.split("#")[0] for d in docs}
    assert {"returns-and-exchanges.md", "warranty-and-repairs.pdf", "catalog.csv"} <= sources
    pdf = next(d for d in docs if d.source.endswith(".pdf"))
    assert "## What the warranty does not cover" in pdf.text  # headings recovered from PDF text


def test_heading_chunks_keep_section_context():
    chunks = heading_chunks(DOC)
    assert [c.section for c in chunks] == ["Returns", "Shipping"]
    assert chunks[0].text.startswith("Policy > Returns:")
    assert chunks[0].citation == "policy.md › Returns"


def test_packed_chunks_merge_small_sections():
    chunks = packed_chunks(DOC, size=800)
    assert len(chunks) == 1 and chunks[0].section == "Returns; Shipping"


def test_fixed_chunks_respect_size_and_overlap():
    long = Document("long.md", "Long", " ".join(f"word{i}" for i in range(400)))
    chunks = fixed_chunks(long, size=200, overlap=40)
    assert all(len(c.text) <= 200 for c in chunks)
    assert len(chunks) > 1
    # consecutive chunks overlap
    assert chunks[0].text.split()[-1] in chunks[1].text.split()


def test_chunk_ids_are_unique(settings):
    chunks = chunk_documents(load_documents(settings.docs_dir), "packed")
    assert len({c.id for c in chunks}) == len(chunks)


def test_hybrid_search_finds_the_right_policy(app):
    hits = app.retriever.search("Is cash on delivery available for custom orders?", k=3)
    assert hits[0].chunk.source == "payments-and-cod.md"
    assert 0 < hits[0].score <= 1


def test_confidence_flags_out_of_scope_questions(app):
    in_scope = app.retriever.search("How long is the return window?", k=4)
    out_scope = app.retriever.search("What is the capital of France?", k=4)
    assert not app.retriever.confidence("How long is the return window?", in_scope)["low_confidence"]
    assert app.retriever.confidence("What is the capital of France?", out_scope)["low_confidence"]
