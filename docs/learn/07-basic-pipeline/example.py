from pathlib import Path
from tempfile import TemporaryDirectory

from ragforge import Document, PipelineConfig, RAGPipeline

with TemporaryDirectory() as folder:
    config_file = Path(folder) / "rag.yaml"
    PipelineConfig.model_validate({"store": {"path": "index.json"}}).save(config_file)
    pipe = RAGPipeline.from_config(config_file)
    pipe.ingest_documents([Document(source="dock", text="The ferry leaves at noon.")])
    reopened = RAGPipeline.from_config(config_file)
    response = reopened.query("When does the ferry leave?")
    print(response.answer)
    assert response.sources[0].source == "dock"
