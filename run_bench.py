import csv
import re
import statistics
import subprocess

BINARY = "./task2"
SIZES = [600, 1200, 1800]
PROCS = [1, 4, 9]
REPEATS = 3

def run_once(n, p):
    cmd = ["mpiexec", "--allow-run-as-root", "--oversubscribe", "-n", str(p), BINARY, str(n)]
    out = subprocess.check_output(cmd, text=True)

    seq = float(re.search(r"seq time:\s*([0-9.eE+-]+)", out).group(1))
    par = float(re.search(r"par time:\s*([0-9.eE+-]+)", out).group(1))
    diff = float(re.search(r"max diff:\s*([0-9.eE+-]+)", out).group(1))
    return seq, par, diff

def main():
    rows = []
    for n in SIZES:
        for p in PROCS:
            seq_times, par_times, diffs = [], [], []
            for _ in range(REPEATS):
                s, t, d = run_once(n, p)
                seq_times.append(s)
                par_times.append(t)
                diffs.append(d)

            t_seq = statistics.median(seq_times)
            t_par = statistics.median(par_times)
            max_diff = max(diffs)
            speedup = t_seq / t_par
            eff = speedup / p

            print(f"n={n:4d}, p={p:2d} | seq={t_seq:.4f}s, par={t_par:.4f}s, S={speedup:.2f}x, E={eff*100:.1f}%, diff={max_diff:.1e}")
            rows.append({
                "n": n,
                "p": p,
                "seq_time": t_seq,
                "par_time": t_par,
                "speedup": speedup,
                "efficiency": eff,
                "max_diff": max_diff,
            })

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["n", "p", "seq_time", "par_time", "speedup", "efficiency", "max_diff"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved results.csv")

if __name__ == "__main__":
    main()