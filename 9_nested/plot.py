import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def total_threads(row):
    if row["mode"] == "nested":
        return int(row["outer_threads"]) * int(row["inner_threads"])
    return int(row["outer_threads"])

def main():
    # if len(sys.argv) < 2:
    #     print("Usage: python plot_nested_bench.py nested_bench.csv [charts_dir]")
    #     sys.exit(1)

    csv_path = "9_nested/nested_bench.csv"
    out_dir = "charts"
    ensure_dir(out_dir)

    df = pd.read_csv(csv_path)

    num_cols = ["nrows","ncols","outer_threads","inner_threads","outer_chunk","inner_chunk","time_sec","speedup_vs_seq"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["total_threads"] = df.apply(total_threads, axis=1)

    df = df.dropna(subset=["nrows","ncols","time_sec","speedup_vs_seq","total_threads","mode"])

    df["n"] = df["nrows"].astype(int).astype(str) + "x" + df["ncols"].astype(int).astype(str)

    for n, dfn in df.groupby("n"):
        plt.figure()
        for mode, dfm in dfn.groupby("mode"):
            agg = (dfm.groupby("total_threads", as_index=False)
                      .agg(time_sec=("time_sec","mean"))
                      .sort_values("total_threads"))
            plt.plot(agg["total_threads"], agg["time_sec"], marker="o", label=mode)

        plt.xlabel("Общий бюджет потоков")
        plt.ylabel("Время, сек")
        plt.title(f"Время vs потоки ({n})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{n}_time.png"), dpi=200)
        plt.close()

        plt.figure()
        for mode, dfm in dfn.groupby("mode"):
            agg = (dfm.groupby("total_threads", as_index=False)
                      .agg(speedup=("speedup_vs_seq","mean"))
                      .sort_values("total_threads"))
            plt.plot(agg["total_threads"], agg["speedup"], marker="o", label=mode)

        plt.xlabel("Общий бюджет потоков")
        plt.ylabel("Ускорение (seq/par)")
        plt.title(f"Ускорение vs потоки ({n})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{n}_speedup.png"), dpi=200)
        plt.close()

    base = (df.groupby(["n","mode","total_threads"], as_index=False)
              .agg(time_sec=("time_sec","mean"),
                   speedup=("speedup_vs_seq","mean")))

    mean_df = (base.groupby(["mode","total_threads"], as_index=False)
                    .agg(time_sec=("time_sec","mean"),
                         speedup=("speedup","mean"))
                    .sort_values("total_threads"))

    plt.figure()
    for mode, dfm in mean_df.groupby("mode"):
        plt.plot(dfm["total_threads"], dfm["time_sec"], marker="o", label=mode)
    plt.xlabel("Общий бюджет потоков")
    plt.ylabel("Среднее время, сек")
    plt.title("Среднее время vs потоки (усреднение по размерам)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mean_time.png"), dpi=200)
    plt.close()

    plt.figure()
    for mode, dfm in mean_df.groupby("mode"):
        plt.plot(dfm["total_threads"], dfm["speedup"], marker="o", label=mode)
    plt.xlabel("Общий бюджет потоков")
    plt.ylabel("Среднее ускорение (seq/par)")
    plt.title("Среднее ускорение vs потоки (усреднение по размерам)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mean_speedup.png"), dpi=200)
    plt.close()

    df_sched = df.copy()
    df_sched["sched_tag"] = df_sched.apply(
        lambda r: (f"{r['outer_sched']}" if r["mode"] == "outer"
                   else f"{r['outer_sched']}|{r['inner_sched']}"),
        axis=1
    )

    for n, dfn in df_sched.groupby("n"):
        for mode, dfm in dfn.groupby("mode"):
            plt.figure()
            for tag, dft in dfm.groupby("sched_tag"):
                agg = (dft.groupby("total_threads", as_index=False)
                          .agg(time_sec=("time_sec","mean"))
                          .sort_values("total_threads"))
                plt.plot(agg["total_threads"], agg["time_sec"], marker="o", label=tag)

            plt.xlabel("Общий бюджет потоков")
            plt.ylabel("Время, сек")
            plt.title(f"Schedule сравнение: {mode} ({n})")
            plt.grid(True)
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{n}_{mode}_schedules_time.png"), dpi=200)
            plt.close()

    print(f"Saved charts to: {out_dir}")

if __name__ == "__main__":
    main()
