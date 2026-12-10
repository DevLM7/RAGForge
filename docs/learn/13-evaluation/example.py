from ragforge.evaluation import ndcg, precision_at_k, recall_at_k, reciprocal_rank

ranking = ["other", "atlas/power", "atlas/weather"]
judgments = {"atlas/power": 2, "atlas/weather": 1}
print("precision", precision_at_k(ranking, judgments, 3))
print("recall", recall_at_k(ranking, judgments, 3))
print("MRR", reciprocal_rank(ranking, judgments, 3))
print("nDCG", round(ndcg(ranking, judgments, 3), 3))
assert reciprocal_rank(ranking, judgments, 3) == 0.5
