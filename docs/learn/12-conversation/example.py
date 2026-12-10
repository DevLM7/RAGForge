from ragforge import Document, RAGPipeline, Turn

pipe = RAGPipeline()
pipe.ingest_documents(
    [Document(source="microgrid", text="The Harbor battery capacity is 120 kWh.")]
)
first = pipe.query("Tell me about the Harbor battery.")
second = pipe.query(
    "What capacity?",
    history=[Turn(question="Tell me about the Harbor battery.", answer=first.answer)],
)
print(second.answer)
assert second.sources[0].source == "microgrid"
