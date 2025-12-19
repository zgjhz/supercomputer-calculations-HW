#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLS = {"method", "n", "threads", "time_sec", "speedup_vs_seq"}

def main():

    path = "7_reduc/reduce_mutex_bench.csv"
    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(sorted(missing)))
        sys.exit(1)

    df["method"] = df["method"].astype(str)
    df["n"] = df["n"].astype(int)
    df["threads"] = df["threads"].astype(int)

    for n_val, dfn in df.groupby("n"):
        dfn = dfn.copy()


        plt.figure()
        for m, dfm in dfn.groupby("method"):
            d = dfm.sort_values("threads")
            plt.plot(d["threads"], d["time_sec"], marker="o", label=m)
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"n={n_val}: время работы по методам")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_t = f"reduce_n{n_val}_time_by_method.png"
        plt.savefig(fname_t)
        plt.show()


        plt.figure()
        for m, dfm in dfn.groupby("method"):
            d = dfm.sort_values("threads")
            plt.plot(d["threads"], d["speedup_vs_seq"], marker="o", label=m)
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"n={n_val}: ускорение по методам")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_s = f"reduce_n{n_val}_speedup_by_method.png"
        plt.savefig(fname_s)
        plt.show()


    if df["n"].nunique() > 1:
        gmean = (
            df.groupby(["method", "threads"])
              .agg({"time_sec": "mean", "speedup_vs_seq": "mean"})
              .reset_index()
        )


        plt.figure()
        for m, dfm in gmean.groupby("method"):
            d = dfm.sort_values("threads")
            plt.plot(d["threads"], d["time_sec"], marker="o", label=m)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее время, с (по всем n)")
        plt.title("Среднее время работы по методам")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("reduce_mean_time_by_method.png")
        plt.show()


        plt.figure()
        for m, dfm in gmean.groupby("method"):
            d = dfm.sort_values("threads")
            plt.plot(d["threads"], d["speedup_vs_seq"], marker="o", label=m)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее ускорение (по всем n)")
        plt.title("Среднее ускорение по методам")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("reduce_mean_speedup_by_method.png")
        plt.show()

if __name__ == "__main__":
    main()
