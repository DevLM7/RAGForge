import pytest

from ragforge.config import GenerationConfig, PipelineConfig
from ragforge.models import Document
from ragforge.pipeline import RAGPipeline

QUESTION = "How many iPhones were sold in 2026?"


@pytest.mark.parametrize(
    "passage",
    [
        "iPhone revenue was $254,098 million in 2026.",
        "In 2026 iPhones sold for $999.",
        "Apple sold iPhone 17 and iPhone 18 models in 2026.",
        "Apple sold 12% more iPhones in 2026.",
        "Apple didn't sell 210 million iPhones in 2026.",
        "Apple sold 210 million iPhones in 2025 and discussed 2026.",
        "Apple could have sold 210 million iPhones in 2026.",
        "Apple shipped 210 million iPhones in 2026.",
        "There were no changes to internal controls during the fourth quarter of 2026.",
    ],
)
def test_unit_count_rejects_passages_without_an_actual_sales_count(passage):
    pipe = RAGPipeline(PipelineConfig(generation=GenerationConfig(provider="extractive")))
    pipe.ingest_documents([Document(source="report.pdf", page=2, text=passage)])
    result = pipe.query(QUESTION)
    assert result.insufficient
    assert result.sources == []


@pytest.mark.parametrize(
    "passage",
    [
        "In 2026 Apple sold 210 million iPhones.",
        "In 2026, 210 million iPhones were sold.",
    ],
)
def test_unit_count_cites_an_explicit_count_for_the_requested_period(passage):
    pipe = RAGPipeline(PipelineConfig(generation=GenerationConfig(provider="extractive")))
    pipe.ingest_documents([Document(source="report.pdf", page=4, text=passage)])
    answer = pipe.query(QUESTION)
    assert not answer.insufficient
    assert passage in answer.answer
    assert answer.sources[0].page == 4
