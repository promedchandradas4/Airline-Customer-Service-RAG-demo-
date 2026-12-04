"""Load policy markdown files and split them into one chunk per '## ' section."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str        # "<file stem>::<heading slug>", used as the citation key
    doc: str       # human title of the source document
    title: str     # section heading
    text: str      # section body


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_chunks(policy_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        content = path.read_text(encoding="utf-8")
        doc_title = path.stem.replace("_", " ").title()
        title_match = re.match(r"#\s+(.+)", content)
        if title_match:
            doc_title = title_match.group(1).strip()

        sections = re.split(r"^##\s+", content, flags=re.M)[1:]
        for section in sections:
            heading, _, body = section.partition("\n")
            heading = heading.strip()
            chunks.append(Chunk(
                id=f"{path.stem}::{slugify(heading)}",
                doc=doc_title,
                title=heading,
                text=body.strip(),
            ))
    return chunks
