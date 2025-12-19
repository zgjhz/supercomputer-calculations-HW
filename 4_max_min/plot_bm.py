#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

def main():
    # if len(sys.argv) < 2:
    #     print("Usage: python plot_row_minmax.py row_minmax_bench.csv")
    #     sys.exit(1)

    path = "4_max_min/bm_table.csv"
    df = pd.read_csv(path)

    required = {"nrows", "ncols", "threads", "time_sec", "speedup_vs_seq"}
    missing = required - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(missing))
        sys.exit(1)

    df["n"] = df["nrows"]

    for n, dfn in df.groupby("n"):
        dfn = dfn.sort_values("threads")

        plt.figure()
        plt.plot(dfn["threads"], dfn["time_sec"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"n={n}: время исполнения")
        plt.grid(True)
        plt.tight_layout()
        fname_t = f"4_max_min/charts/rowminmax_n{n}_time.png"
        plt.savefig(fname_t)
        plt.show()

        plt.figure()
        plt.plot(dfn["threads"], dfn["speedup_vs_seq"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"n={n}: ускорение")
        plt.grid(True)
        plt.tight_layout()
        fname_s = f"4_max_min/charts/rowminmax_n{n}_speedup.png"
        plt.savefig(fname_s)
        plt.show()

    mean_df = (
        df.groupby("threads")
          .agg({"time_sec": "mean", "speedup_vs_seq": "mean"})
          .reset_index()
          .sort_values("threads")
    )

    plt.figure()
    plt.plot(mean_df["threads"], mean_df["time_sec"], marker="o")
    plt.xlabel("Число потоков")
    plt.ylabel("Среднее время, с (по всем n)")
    plt.title("Усреднённое время по всем размерам матриц")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("4_max_min/charts/rowminmax_mean_time.png")
    plt.show()

    plt.figure()
    plt.plot(mean_df["threads"], mean_df["speedup_vs_seq"], marker="o")
    plt.xlabel("Число потоков")
    plt.ylabel("Среднее ускорение (по всем n)")
    plt.title("Усреднённое ускорение по всем размерам матриц")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("4_max_min/charts/rowminmax_mean_speedup.png")
    plt.show()

if __name__ == "__main__":
    main()
