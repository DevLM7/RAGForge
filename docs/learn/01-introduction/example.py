from ragforge import Document, RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest_documents([Document(source="field-guide", text="A dragonfly has six legs.")])
result = pipeline.query("How many legs does a dragonfly have?")
print(result.answer)
assert result.sources[0].source == "field-guide"
