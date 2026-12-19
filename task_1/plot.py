import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
graphs = folder / "graphs"
graphs.mkdir(exist_ok=True)

# У каждого способа разбиения свой столбец времени в measurements.csv.
methods = {
    "by_rows": "По строкам",
    "by_columns": "По столбцам",
    "by_blocks": "По блокам",
}

# Группируем повторы по размеру матрицы и числу процессов.
samples = {}
counts = set()
with open(folder / "measurements.csv", encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        size = (int(row["rows"]), int(row["columns"]))
        count = int(row["processes"])
        counts.add(count)
        if size not in samples:
            samples[size] = {}
        samples[size].setdefault(count, []).append(row)

processes = sorted(counts)
results = []

for method, name in methods.items():
    # Три графика в один ряд для каждого способа разбиения.
    fig, (time_plot, speed_plot, efficiency_plot) = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Разбиение {name.lower()}", fontsize=15)

    for size in sorted(samples):
        rows, columns = size
        label = f"{rows} × {columns}"
        times = {}

        for count in sorted(samples[size]):
            repeats = samples[size][count]
            times[count] = median(float(row[method + "_s"]) for row in repeats)

        if 1 not in times or min(times.values()) <= 0:
            raise SystemExit(f"Для {label} нужны положительные времена и замер на одном процессе.")

        speedup = []
        efficiency = []
        for p in times:
            speed = times[1] / times[p]
            eff = speed / p
            speedup.append(speed)
            efficiency.append(eff)
            results.append([rows, columns, p, name, round(times[p] * 1000, 7),
                            round(speed, 5), round(eff * 100, 3)])

        points = list(times)
        time_plot.plot(points, list(times.values()), "o-", label=label)
        speed_plot.plot(points, speedup, "o-", label=label)
        efficiency_plot.plot(points, efficiency, "o-", label=label)

    time_plot.set_title("Время работы")
    time_plot.set_ylabel("Секунды (логарифмическая шкала)")
    time_plot.set_yscale("log")
    time_plot.margins(y=0.2)

    speed_plot.set_title("Ускорение S = T₁ / Tₚ")
    speed_plot.plot(processes, processes, "k--", label="Идеальное")

    efficiency_plot.set_title("Эффективность E = S / p")
    efficiency_plot.axhline(1, color="black", linestyle="--", label="Идеальная")

    for plot in fig.axes:
        plot.set_xlabel("Число процессов p")
        plot.set_xticks(processes)
        plot.grid(alpha=0.5)

    time_plot.legend(loc="upper right", ncol=2, fontsize=9)
    speed_plot.legend(loc="upper left")
    efficiency_plot.legend()
    fig.tight_layout()
    fig.savefig(graphs / f"{method}.png", dpi=160)
    plt.close(fig)

with open(folder / "results.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["rows", "columns", "processes", "method",
                     "time_ms", "speedup", "efficiency_percent"])
    writer.writerows(results)
