from ragforge import Document, PipelineConfig, RAGPipeline

docs = [
    Document(source="power", text="Solar battery capacity is 120 kWh."),
    Document(source="shipping", text="The ferry uses a diesel motor."),
]
for method in ("bm25", "dense", "hybrid"):
    pipe = RAGPipeline(PipelineConfig.model_validate({"retrieval": {"method": method}}))
    pipe.ingest_documents(docs)
    first = pipe.retrieve("solar battery capacity")[0]
    print(method, first.chunk.source, first.scores)
    assert first.chunk.source == "power"
