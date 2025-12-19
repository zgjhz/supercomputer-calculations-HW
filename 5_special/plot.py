#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLS = {
    "matrix_type", "bandwidth", "nrows", "ncols",
    "schedule", "threads", "time_sec", "speedup_vs_seq"
}

def main():
    path = "bench_upper.csv"
    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(sorted(missing)))
        sys.exit(1)

    df["schedule"] = df["schedule"].astype(str).str.lower()
    df["matrix_type"] = df["matrix_type"].astype(str)

    for (mt, n), dfg in df.groupby(["matrix_type", "nrows"]):
        dfg = dfg.copy()

        plt.figure()
        for sched, dfs in dfg.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["time_sec"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"{mt}, n={n}: время исполнения (по schedule)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_t = f"{mt}_n{n}_time_by_schedule.png"
        plt.savefig(fname_t)
        plt.show()

        plt.figure()
        for sched, dfs in dfg.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["speedup_vs_seq"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"{mt}, n={n}: ускорение (по schedule)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_s = f"{mt}_n{n}_speedup_by_schedule.png"
        plt.savefig(fname_s)
        plt.show()

    grouped_mean = (
        df.groupby(["matrix_type", "schedule", "threads"])
          .agg({"time_sec": "mean", "speedup_vs_seq": "mean"})
          .reset_index()
    )

    for (mt), dfg in grouped_mean.groupby("matrix_type"):
        dfg = dfg.copy()

        plt.figure()
        for sched, dfs in dfg.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["time_sec"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее время, с (по всем n)")
        plt.title(f"{mt}: усреднённое время по schedule")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_mt_t = f"{mt}_mean_time_by_schedule.png"
        plt.savefig(fname_mt_t)
        plt.show()

        plt.figure()
        for sched, dfs in dfg.groupby("schedule"):
            dfs = dfs.sort_values("threads")
            plt.plot(dfs["threads"], dfs["speedup_vs_seq"],
                     marker="o", label=sched)
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее ускорение (по всем n)")
        plt.title(f"{mt}: усреднённое ускорение по schedule")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        fname_mt_s = f"{mt}_mean_speedup_by_schedule.png"
        plt.savefig(fname_mt_s)
        plt.show()

if __name__ == "__main__":
    main()
