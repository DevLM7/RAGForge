from ragforge import Document
from ragforge.chunking import TextChunker
from ragforge.config import ChunkConfig
from ragforge.embeddings import HashEmbedder

doc = Document(source="notes", text="Pears grow here. Apples grow there. Buses stop nearby.")
for method in ("fixed", "sliding", "recursive", "semantic", "token"):
    size = 5 if method == "token" else 22
    chunks = TextChunker(
        ChunkConfig.model_validate({"strategy": method, "size": size, "overlap": 2}),
        HashEmbedder(),
    ).split(doc)
    print(method, [(c.start, c.end, c.text) for c in chunks])
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)
