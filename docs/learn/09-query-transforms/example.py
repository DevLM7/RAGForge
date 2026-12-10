from ragforge.advanced import query_variants

queries = query_variants(
    "ferry and bikes",
    synonyms={"bikes": "bicycles"},
    rewrite=lambda _: "What are the ferry bicycle rules?",
    hypothetical=lambda _: "Passengers may carry bicycles on the ferry.",
)
print(*queries, sep="\n")
assert "ferry" in queries and "bikes" in queries
