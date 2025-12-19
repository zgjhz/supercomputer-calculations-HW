import sys
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("Usage: python plot_minmax.py minmax_bench.csv")
    sys.exit(1)

df = pd.read_csv(sys.argv[1])

for n, dfn in df.groupby("n"):
    for y, title in [("time_sec", "Время, с"), ("speedup_vs_seq", "Ускорение (seq/parallel)")]:
        plt.figure()
        for m, dfm in dfn.groupby("method"):
            d = dfm.sort_values("threads")
            plt.plot(d["threads"], d[y], marker="o", label=m)
        plt.xlabel("Потоки")
        plt.ylabel(title)
        plt.title(f"n={n}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{n}_{y}.png")
        plt.show()

mean_df = df.groupby(["method", "threads"]).mean().reset_index()

for y, title in [("time_sec", "Среднее время (по всем n), с"),
                 ("speedup_vs_seq", "Среднее ускорение (по всем n)")]:
    plt.figure()
    for m, dfm in mean_df.groupby("method"):
        d = dfm.sort_values("threads")
        plt.plot(d["threads"], d[y], marker="o", label=m)
    plt.xlabel("Потоки")
    plt.ylabel(title)
    plt.title("Усреднённые результаты по всем размерам задач")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"mean_{y}.png")
    plt.show()
