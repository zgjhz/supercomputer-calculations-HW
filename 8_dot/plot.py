#!/usr/bin/env python3
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLS = {"M", "N", "threads", "chunk", "seq_time", "sec_time", "speedup_vs_seq"}

def read_and_validate_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print("Missing columns in CSV:", ", ".join(sorted(missing)))
        sys.exit(1)

    for c in ["M", "N", "threads", "chunk"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in ["seq_time", "sec_time", "speedup_vs_seq"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["M", "N", "threads", "chunk", "seq_time", "sec_time", "speedup_vs_seq"]).copy()

    df["M"] = df["M"].astype(int)
    df["N"] = df["N"].astype(int)
    df["threads"] = df["threads"].astype(int)
    df["chunk"] = df["chunk"].astype(int)

    return df


def plot_per_mn(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    for (M, N), dmn in df.groupby(["M", "N"], sort=True):
        dmn = dmn.copy()

        seq_t = float(dmn["seq_time"].median())

        plt.figure()
        for chunk, dch in dmn.groupby("chunk", sort=True):
            dch = dch.sort_values("threads")
            plt.plot(dch["threads"], dch["sec_time"], marker="o", label=f"chunk={chunk}")

        plt.axhline(seq_t, linestyle="--", label=f"seq (t={seq_t:.6f} s)")
        plt.xlabel("Число потоков")
        plt.ylabel("Время, с")
        plt.title(f"Dot (sections): время, M={M}, N={N}")
        plt.grid(True)
        plt.legend(title="Параметры", fontsize=9)
        plt.tight_layout()
        plt.savefig(outdir / f"dot_sections_M{M}_N{N}_time.png", dpi=200)
        plt.close()

        plt.figure()
        for chunk, dch in dmn.groupby("chunk", sort=True):
            dch = dch.sort_values("threads")
            plt.plot(dch["threads"], dch["speedup_vs_seq"], marker="o", label=f"chunk={chunk}")

        plt.axhline(1.0, linestyle="--", label="ideal = 1.0")
        plt.xlabel("Число потоков")
        plt.ylabel("Ускорение (T_seq / T_par)")
        plt.title(f"Dot (sections): ускорение, M={M}, N={N}")
        plt.grid(True)
        plt.legend(title="Параметры", fontsize=9)
        plt.tight_layout()
        plt.savefig(outdir / f"dot_sections_M{M}_N{N}_speedup.png", dpi=200)
        plt.close()


def plot_means(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    if df[["M", "N"]].drop_duplicates().shape[0] > 1:
        plt.figure()
        for (M, N), dmn in df.groupby(["M", "N"], sort=True):
            g = dmn.groupby("threads", as_index=False)["sec_time"].mean().sort_values("threads")
            plt.plot(g["threads"], g["sec_time"], marker="o", label=f"M={M},N={N}")
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее время, с (усреднение по chunk)")
        plt.title("Dot (sections): среднее время по chunk для каждого (M,N)")
        plt.grid(True)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / "dot_sections_mean_time_by_mn.png", dpi=200)
        plt.close()

        plt.figure()
        for (M, N), dmn in df.groupby(["M", "N"], sort=True):
            g = dmn.groupby("threads", as_index=False)["speedup_vs_seq"].mean().sort_values("threads")
            plt.plot(g["threads"], g["speedup_vs_seq"], marker="o", label=f"M={M},N={N}")
        plt.axhline(1.0, linestyle="--", label="ideal = 1.0")
        plt.xlabel("Число потоков")
        plt.ylabel("Среднее ускорение (усреднение по chunk)")
        plt.title("Dot (sections): среднее ускорение по chunk для каждого (M,N)")
        plt.grid(True)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / "dot_sections_mean_speedup_by_mn.png", dpi=200)
        plt.close()

    gmean = (
        df.groupby("threads", as_index=False)
          .agg(sec_time=("sec_time", "mean"),
               speedup_vs_seq=("speedup_vs_seq", "mean"))
          .sort_values("threads")
    )

    plt.figure()
    plt.plot(gmean["threads"], gmean["sec_time"], marker="o")
    plt.xlabel("Число потоков")
    plt.ylabel("Среднее время, с (по всем M,N,chunk)")
    plt.title("Dot (sections): среднее время (глобально)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outdir / "dot_sections_mean_time.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(gmean["threads"], gmean["speedup_vs_seq"], marker="o")
    plt.axhline(1.0, linestyle="--", label="ideal = 1.0")
    plt.xlabel("Число потоков")
    plt.ylabel("Среднее ускорение (по всем M,N,chunk)")
    plt.title("Dot (sections): среднее ускорение (глобально)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "dot_sections_mean_speedup.png", dpi=200)
    plt.close()


def main():
    path = "8_dot/dot_sections_bench.csv"
    outdir = Path("plots_dot_sections")

    df = read_and_validate_csv(path)

    df = df.sort_values(["M", "N", "chunk", "threads"]).reset_index(drop=True)

    plot_per_mn(df, outdir)
    plot_means(df, outdir)

    print(f"Saved plots to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
