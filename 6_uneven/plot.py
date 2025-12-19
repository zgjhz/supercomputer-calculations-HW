#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLS = {
    "schedule", "threads", "N", "chunk", "time_sec", "speedup_vs_seq"
}

def main():

    path = "6_uneven/uneven_bench_500000.csv"
    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(sorted(missing)))
        sys.exit(1)

    df["schedule"] = df["schedule"].astype(str).str.lower()

    for N, dfn in df.groupby("N"):
        dfn = dfn.copy()

        plt.figure()
        for sched, dfs in dfn.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["time_sec"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"Неравномерный цикл: N={N}, время (по schedule)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"uneven_N{N}_time_by_schedule.png")
        plt.show()

        plt.figure()
        for sched, dfs in dfn.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["speedup_vs_seq"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"Неравномерный цикл: N={N}, ускорение (по schedule)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"uneven_N{N}_speedup_by_schedule.png")
        plt.show()

    if df["N"].nunique() > 1:
        grouped = (
            df.groupby(["schedule", "threads"])
              .agg({"time_sec": "mean", "speedup_vs_seq": "mean"})
              .reset_index()
        )

        plt.figure()
        for sched, dfs in grouped.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["time_sec"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее время, с (по всем N)")
        plt.title("Неравномерный цикл: среднее время по schedule")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("uneven_mean_time_by_schedule.png")
        plt.show()

        plt.figure()
        for sched, dfs in grouped.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["speedup_vs_seq"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее ускорение (по всем N)")
        plt.title("Неравномерный цикл: среднее ускорение по schedule")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("uneven_mean_speedup_by_schedule.png")
        plt.show()

if __name__ == "__main__":
    main()
