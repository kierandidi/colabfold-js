"""Read STAR categories for offline tools (requires the gemmi Python package)."""
from collections.abc import Iterator

from gemmi import cif


def category_rows(block: cif.Block, category: str) -> Iterator[dict[str, str]]:
    """Yield rows with lowercase field names, retaining the CIF missing-value markers."""
    table = block.find_mmcif_category(category + ".")
    names = [tag.split(".", 1)[1].lower() for tag in table.tags]
    for row in table:
        yield dict(zip(names, (v if v in ("?", ".") else cif.as_string(v) for v in row)))


def atom_rows(doc: cif.Document) -> Iterator[dict[str, str]]:
    """Read the first data block containing an atom site category."""
    for block in doc:
        if block.find_mmcif_category("_atom_site."):
            yield from category_rows(block, "_atom_site")
            return
