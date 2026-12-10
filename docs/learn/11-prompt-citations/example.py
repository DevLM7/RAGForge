from ragforge import Document, RAGPipeline
from ragforge.generation import ground

pipe = RAGPipeline()
pipe.ingest_documents([Document(source="observatory", page=2, text="Rainfall was 7 millimeters.")])
answer = pipe.query("What was the rainfall?")
print(answer.sources[0].model_dump())
assert ground("Rainfall was 90 millimeters [S99]", answer.sources)[2]
