from __future__ import annotations

from dataclasses import dataclass, field


ANSWER_TYPES = {"boolean", "date", "free_text", "name", "names", "number"}


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    answer_type: str



@dataclass(frozen=True)
class AnswerResult:
    answer: object
    citations: list[tuple[str, int]]
    notes: list[str]
    llm_metrics: dict | None = None


@dataclass(frozen=True)
class Block:
    block_id: str            # e.g. "/page/0/SectionHeader/0"
    block_type: str          # SectionHeader | Text | ListGroup | Table | PageHeader
    page: int                # 0-indexed as in Datalab
    page_number: int         # 1-indexed (page + 1)
    markdown: str            # block markdown text
    html: str                # block HTML
    bbox: list[float] | None  # [x0, y0, x1, y1] or None
    section_hierarchy: dict[str, str]  # depth_key -> parent_block_id
    inference_failed: bool


@dataclass(frozen=True)
class Section:
    section_id: str          # parent SectionHeader block_id, or "__root__" for orphans
    heading_text: str        # markdown of the SectionHeader block, or "" for root
    blocks: tuple[Block, ...]
    doc_id: str
    page_numbers: tuple[int, ...]  # unique 1-indexed pages spanned, sorted
    markdown: str            # concatenated block markdown ("\n\n" joined)


@dataclass
class EnrichedPageRecord:
    # Core identity (Pass 1)
    doc_id: str
    page_number: int
    plain_text: str
    search_text: str
    markdown: str

    # Block-level data (Pass 1)
    blocks: list[dict] = field(default_factory=list)  # serialized Block dicts
    block_count: int = 0
    page_role: str = "body"  # body | header | signature | table | annex

    # Enrichment (Pass 2, initially None)
    doc_type: str | None = None
    concept_tags: dict[str, float] | None = None
    entities: list[dict] | None = None

    # Retrieval augmentation (Pass 3, initially None)
    contextual_prefix: str | None = None
    retrieval_summary: str | None = None
    aliases: list[str] | None = None
    question_family_tags: list[str] | None = None
    hypothetical_questions: list[str] | None = None
    article_references: list[str] | None = None

    # Provenance
    parser: str = "marker"
    doc_markdown_path: str | None = None


@dataclass
class DocumentMeta:
    doc_id: str
    page_count: int
    block_count: int
    parse_quality_score: float | None

    # Filled by Pass 2
    doc_type: str | None = None
    jurisdiction: str | None = None
    parties: list[dict] | None = None
    judges: list[str] | None = None
    dates: list[dict] | None = None
    cited_documents: list[dict] | None = None
    defined_terms: list[dict] | None = None
