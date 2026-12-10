from ragforge.chunking import clean
from ragforge.config import LoaderConfig
from ragforge.ingestion import FileLoader

loader = FileLoader(LoaderConfig())
[document] = loader.parse("inventory.csv", b"name,count\nfield recorder,3")
document = clean(document)
print(document.text)
assert document.metadata["format"] == "csv"
