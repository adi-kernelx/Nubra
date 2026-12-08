from __future__ import annotations

from datetime import date

from planner.api.schemas import DraftCitation, DraftNotAllowedItem, DraftOutput, DraftPlanItem
from planner.corpus import load_corpus
from planner.ingest.models import Chunk
from planner.pipeline.grounding import ground


def _chunk(cid: str, doc_id: str, doc: str, page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        document=doc,
        page=page,
        section_path="1",
        text=text,
        source="text",
        status="in_force",
    )


def test_grounding_exact_snap_drop_and_remove() -> None:
    corpus = load_corpus("config/corpus.yaml")
    c1 = _chunk(
        "01-p003-001",
        "01",
        "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
        3,
        "Brokers shall not permit open APIs and allow access only through a unique vendor client specific API key.",
    )
    c10 = _chunk(
        "10-p040-001",
        "10",
        "10_NSE_2025-04-29_Trading-Software-Circular.pdf",
        40,
        "Algo orders with order type as Market Order are not permitted.",
    )
    id_map = {"C1": c1, "C10": c10}

    draft = DraftOutput(
        plan=[
            DraftPlanItem(
                step="Use unique API keys",
                why="Open APIs are forbidden",
                citations=[DraftCitation(id="C1", quote="  Not Permit OPEN apis and allow access  ")],
            ),
            DraftPlanItem(
                step="Near quote should snap",
                why="Traceability requirement",
                citations=[DraftCitation(id="C1", quote="allow access only thru a unique vendor client specific API key")],
            ),
            DraftPlanItem(
                step="Bad quote and unknown id",
                why="Should be removed completely",
                citations=[
                    DraftCitation(id="C99", quote="anything"),
                    DraftCitation(id="C1", quote="completely fabricated text not in chunk at all"),
                ],
            ),
        ],
        not_allowed=[
            DraftNotAllowedItem(
                what="Market orders in algo",
                alternative="Use limit orders",
                citations=[DraftCitation(id="C10", quote="Algo orders with order type as Market Order are not permitted.")],
            )
        ],
    )

    grounded, report = ground(draft, id_map, date(2026, 12, 9), corpus)

    assert len(grounded.plan) == 2
    assert grounded.plan[0].citations[0].quote == "not permit open APIs and allow access"
    assert grounded.plan[1].citations[0].quote == "allow access only through a unique vendor client specific API key"
    assert len(grounded.not_allowed) == 0

    assert report.citations_in == 5
    assert report.snapped == 1
    assert report.dropped_unknown_id == 1
    assert report.dropped_quote == 1
    assert report.dropped_inactive == 1
    assert report.items_removed == 2
