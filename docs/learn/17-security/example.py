from ragforge.config import LoaderConfig
from ragforge.ingestion import FileLoader

loader = FileLoader(LoaderConfig())
[doc] = loader.parse("notice.html", b"<p>Open at noon.</p><script>hidden markup</script>")
assert "hidden markup" not in doc.text
try:
    loader.load("https://example.com")
except ValueError as error:
    print(error)
    assert "disabled" in str(error)
