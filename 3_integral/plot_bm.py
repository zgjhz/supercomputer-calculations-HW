#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

def main():
    # if len(sys.argv) < 2:
    #     print("Usage: python plot_integral.py integral_results.csv")
    #     sys.exit(1)

    path = "3_integral/bm_table.csv"
    df = pd.read_csv(path)


    required_cols = {"func", "rule", "N", "threads", "time_sec", "speedup_vs_seq"}
    missing = required_cols - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(missing))
        sys.exit(1)

    for (func, rule, N), dfg in df.groupby(["func", "rule", "N"]):
        dfg = dfg.sort_values("threads")

        plt.figure()
        plt.plot(dfg["threads"], dfg["time_sec"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"{func}, rule={rule}, N={N}: время исполнения")
        plt.grid(True)
        fname_time = f"{func}_{rule}_N{N}_time.png"
        plt.tight_layout()
        plt.savefig(fname_time)
        plt.show()

        plt.figure()
        plt.plot(dfg["threads"], dfg["speedup_vs_seq"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"{func}, rule={rule}, N={N}: ускорение")
        plt.grid(True)
        fname_spd = f"3_integral/charts/{func}_{rule}_N{N}_speedup.png"
        plt.tight_layout()
        plt.savefig(fname_spd)
        plt.show()

    grouped_mean = (
        df.groupby(["func", "rule", "threads"])
          .agg({"time_sec": "mean", "speedup_vs_seq": "mean"})
          .reset_index()
    )

    for (func, rule), dfg in grouped_mean.groupby(["func", "rule"]):
        dfg = dfg.sort_values("threads")

        plt.figure()
        plt.plot(dfg["threads"], dfg["time_sec"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее время, с (по всем N)")
        plt.title(f"{func}, rule={rule}: усреднённое время")
        plt.grid(True)
        fname_time_mean = f"3_integral/charts/mean_{func}_{rule}_time.png"
        plt.tight_layout()
        plt.savefig(fname_time_mean)
        plt.show()

        plt.figure()
        plt.plot(dfg["threads"], dfg["speedup_vs_seq"], marker="o")
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее ускорение (по всем N)")
        plt.title(f"{func}, rule={rule}: усреднённое ускорение")
        plt.grid(True)
        fname_spd_mean = f"3_integral/charts/mean_{func}_{rule}_speedup.png"
        plt.tight_layout()
        plt.savefig(fname_spd_mean)
        plt.show()

if __name__ == "__main__":
    main()
