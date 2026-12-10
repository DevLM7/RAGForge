from ragforge.advanced import GraphIndex

graph = GraphIndex(
    {
        "manual.pdf": ["solar", "battery"],
        "inspection.md": ["battery", "fire alarm"],
        "timetable.csv": ["ferry"],
    }
)
local = graph.search(["solar"], depth=3)
print(local)
assert ("inspection.md", 3) in local
