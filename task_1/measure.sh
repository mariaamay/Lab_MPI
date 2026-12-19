#!/bin/sh
set -e
cd "$(dirname "$0")"

repeats=5
mpicc -O2 main.c -o main
echo "rows,columns,processes,repeat,by_rows_s,by_columns_s,by_blocks_s" > measurements.tmp

for size in 500x1000 1000x2000 2000x3000 3000x4000
do
    rows=${size%x*}
    columns=${size#*x}

    for processes in 1 2 4 8
    do
        echo "Матрица $size, процессов $processes"
        for repeat in $(seq 1 "$repeats")
        do
            output=$(echo "$rows $columns" | mpirun -np "$processes" ./main)
            # Из вывода main.c берём три времени в секундах.
            times=$(printf '%s\n' "$output" | grep -Eo '[0-9]+\.[0-9]+' | paste -sd, -)
            echo "$rows,$columns,$processes,$repeat,$times" >> measurements.tmp
        done
    done
done
mv measurements.tmp measurements.csv
