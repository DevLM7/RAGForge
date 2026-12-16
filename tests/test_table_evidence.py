import pytest

from ragforge.config import GenerationConfig, PipelineConfig
from ragforge.models import Document, Turn
from ragforge.pipeline import RAGPipeline


@pytest.mark.parametrize(
    "header", ["2026 2025 2024", "September 26,\n2026\nSeptember 27,\n2025\nSeptember 28,\n2024"]
)
def test_extracts_the_requested_metric_cell_with_period_and_units(header):
    pipe = RAGPipeline(PipelineConfig(generation=GenerationConfig(provider="extractive")))
    pipe.ingest_documents(
        [
            Document(
                source="morrow.pdf",
                page=50,
                text="Morrow Labs\nCash paid for income taxes, net in 2026 (in millions): $ 49.",
            ),
            Document(
                source="morrow.pdf",
                page=35,
                text=f"Morrow Labs\n(In millions, except per-share figures and shares in thousands)"
                f"\nYears Ended\n{header}\n"
                "Operating income 8,120 7,100 6,300\n"
                "Net income $ 7,420 $ 6,214 $ 5,013",
            ),
            Document(
                source="morrow.pdf",
                page=38,
                text="Morrow Labs\n(In millions)\n2026 2025 2024\nNet income 7,420 6,214 5,013",
            ),
        ]
    )
    answer = pipe.query("What was Morrow's net income in 2026?")
    assert answer.answer == "Net income in 2026 was $7,420 million. [S1]"
    assert answer.sources[0].page == 35
    assert "2026" in answer.sources[0].excerpt and "7,420" in answer.sources[0].excerpt
    assert pipe.query("What was Morrow’s net income for fiscal year 2025?").answer == (
        "Net income in 2025 was $6,214 million. [S1]"
    )
    previous = Turn(question="What was Morrow's net income in 2026?", answer=answer.answer)
    assert pipe.query("And 2025?", history=[previous]).answer == (
        "Net income in 2025 was $6,214 million. [S1]"
    )
    assert pipe.query("What was Morrow's net income in 2031?").insufficient
    assert pipe.query("What was Morrow's adjusted net income in 2026?").insufficient
    assert pipe.query("What was Another Company's net income in 2026?").insufficient


def test_extracts_values_only_when_units_and_matching_columns_support_them():
    pipe = RAGPipeline(PipelineConfig(generation=GenerationConfig(provider="extractive")))
    pipe.ingest_documents(
        [
            Document(
                source="annual.pdf",
                text="(In millions)\n2025 2026\nNet income $ 910 ($ 270)",
                metadata={"topic": "annual"},
            ),
            Document(
                source="draft.pdf",
                text="(In millions)\n2025 2026\nNet income $ 910 ($ 271)",
                metadata={"topic": "draft"},
            ),
            Document(source="partial.pdf", text="2026 2025 2024\nNet income $ 100 $ 86"),
        ]
    )
    question = "What was net income in 2026?"
    assert pipe.query(question).insufficient
    answer = pipe.query(question, metadata={"topic": "annual"})
    assert answer.answer == "Net income in 2026 was ($270) million. [S1]"
    assert answer.sources[0].source == "annual.pdf"
