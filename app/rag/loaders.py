"""Load business documents (Markdown, PDF, CSV catalog) into a common Document shape."""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Document:
    source: str  # file name, used in citations
    title: str
    text: str  # Markdown-style text: "## " marks a section heading
    metadata: dict = field(default_factory=dict)


def _load_markdown(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^# (.+)$", text, re.M)
    return Document(source=path.name, title=m.group(1).strip() if m else path.stem, text=text)


def _looks_like_heading(line: str) -> bool:
    # PDF text loses Markdown markers. Treat short title-case lines with no full stop as headings.
    line = line.strip()
    return 0 < len(line) <= 45 and not line.endswith((".", ",", ":")) and line[0].isupper()


def _load_pdf(path: Path) -> Document:
    reader = PdfReader(str(path))
    raw_lines = "\n".join(page.extract_text() or "" for page in reader.pages).splitlines()
    title = raw_lines[0].strip() if raw_lines else path.stem
    out, para = [f"# {title}"], []
    for line in raw_lines[1:]:
        if _looks_like_heading(line):
            if para:
                out.append(" ".join(para))
                para = []
            out.append(f"\n## {line.strip()}")
        elif line.strip():
            para.append(line.strip())
    if para:
        out.append(" ".join(para))
    return Document(source=path.name, title=title, text="\n".join(out))


def _load_catalog(path: Path) -> list[Document]:
    """One document per product, so each product is retrievable on its own."""
    docs = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stock = int(row["stock"])
            stone = "" if row["stone"] == "none" else f" with {row['stone']}"
            text = (
                f"# {row['name']}\n\n## Product {row['sku']}\n"
                f"{row['name']} (SKU {row['sku']}) is a {row['purity']} {row['metal']} {row['category']}"
                f" weighing {row['weight_g']} g{stone}. Price: ₹{int(row['price_inr']):,}."
                f" {'In stock' if stock else 'Currently out of stock'}. {row['description']}"
            )
            docs.append(Document(source=f"{path.name}#{row['sku']}", title=row["name"], text=text,
                                 metadata={"sku": row["sku"], "category": row["category"]}))
    return docs


def load_documents(docs_dir: str | Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(docs_dir).iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".md":
            docs.append(_load_markdown(path))
        elif suffix == ".pdf":
            docs.append(_load_pdf(path))
        elif suffix == ".csv":
            docs.extend(_load_catalog(path))
    if not docs:
        raise FileNotFoundError(f"No .md, .pdf or .csv documents found in {docs_dir}")
    return docs
