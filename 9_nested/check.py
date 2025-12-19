import pandas as pd

df = pd.read_csv("9_nested/nested_bench.csv")

df["i"] = df[df["speedup_vs_seq"] > 1.0]
a = df.groupby("inner_threads").value_counts()
print(a)