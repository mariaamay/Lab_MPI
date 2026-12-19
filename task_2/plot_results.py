import csv
import matplotlib.pyplot as plt

def load_results(filename="results.csv"):
    rows = []
    with open(filename, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "n": int(r["n"]),
                "p": int(r["p"]),
                "seq_time": float(r["seq_time"]),
                "par_time": float(r["par_time"]),
                "speedup": float(r["speedup"]),
                "efficiency": float(r["efficiency"]),
            })
    return rows

def main():
    rows = load_results()
    sizes = sorted(set(r["n"] for r in rows))
    procs = sorted(set(r["p"] for r in rows))

    # 1. Время выполнения
    plt.figure(figsize=(7, 5))
    for n in sizes:
        sub = [r for r in rows if r["n"] == n]
        plt.plot([r["p"] for r in sub], [r["par_time"] for r in sub], marker="o", label=f"n = {n}")
    plt.title("Время выполнения (алгоритм Кэннона)")
    plt.xlabel("Число процессов p")
    plt.ylabel("Время, с")
    plt.xticks(procs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot1_time.png", dpi=150)
    plt.close()

    # 2. Ускорение
    plt.figure(figsize=(7, 5))
    for n in sizes:
        sub = [r for r in rows if r["n"] == n]
        plt.plot([r["p"] for r in sub], [r["speedup"] for r in sub], marker="o", label=f"n = {n}")
    plt.plot(procs, procs, "--", color="gray", label="Идеал (S = p)")
    plt.title("Ускорение S(p)")
    plt.xlabel("Число процессов p")
    plt.ylabel("Ускорение")
    plt.xticks(procs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot2_speedup.png", dpi=150)
    plt.close()

    # 3. Эффективность
    plt.figure(figsize=(7, 5))
    for n in sizes:
        sub = [r for r in rows if r["n"] == n]
        plt.plot([r["p"] for r in sub], [r["efficiency"] for r in sub], marker="o", label=f"n = {n}")
    plt.axhline(1.0, linestyle="--", color="gray", label="Идеал (E = 1)")
    plt.title("Эффективность E(p)")
    plt.xlabel("Число процессов p")
    plt.ylabel("Эффективность")
    plt.xticks(procs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot3_efficiency.png", dpi=150)
    plt.close()

    print("Saved plot1_time.png, plot2_speedup.png, plot3_efficiency.png")

if __name__ == "__main__":
    main()