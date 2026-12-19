#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define G 6.67430e-11

// общие данные (у каждого процесса своя копия)
int n, rank, nprocs, stride;
long steps;
double dt;

double *m;
double *x, *y, *z;
double *vx, *vy, *vz;
double *f; // силы: [fx(n) | fy(n) | fz(n)] одним куском для одного Allreduce

FILE *out;

void write_row(double t)
{
    fprintf(out, "%.9g", t);
    for (int i = 0; i < n; i++)
        fprintf(out, ",%.9g,%.9g", x[i], y[i]);
    fprintf(out, "\n");
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 3)
    {
        if (rank == 0)
            fprintf(stderr, "Использование: mpirun -np P %s tend input.txt [dt] [stride]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    double tend = atof(argv[1]);
    const char *infile = argv[2];
    dt = (argc > 3) ? atof(argv[3]) : 0.01;
    stride = (argc > 4) ? atoi(argv[4]) : 1;
    if (dt <= 0 || stride < 1)
    {
        if (rank == 0)
            fprintf(stderr, "Неверные параметры\n");
        MPI_Finalize();
        return 1;
    }

    // чтение входных данных, только на процесс 0
    double *init = NULL; // размер n и массив init[7*n] будут разосланы всем процессам
    if (rank == 0)
    {
        FILE *in = fopen(infile, "r");
        if (!in)
        {
            perror("input");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (fscanf(in, "%d", &n) != 1 || n < 1)
        {
            fprintf(stderr, "Плохой файл\n");
            fclose(in);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        init = malloc((size_t)n * 7 * sizeof(double));
        for (int i = 0; i < n; i++)
        {
            if (fscanf(in, "%lf %lf %lf %lf %lf %lf %lf",
                       &init[7 * i], &init[7 * i + 1], &init[7 * i + 2], &init[7 * i + 3],
                       &init[7 * i + 4], &init[7 * i + 5], &init[7 * i + 6]) != 7)
            {
                fprintf(stderr, "Ошибка чтения строки %d\n", i + 1);
                fclose(in);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        fclose(in);
    }

    // раздаём n и все начальные данные всем процессам
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0)
        init = malloc((size_t)n * 7 * sizeof(double));
    MPI_Bcast(init, n * 7, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    m = malloc(n * sizeof(double));
    x = malloc(n * sizeof(double));
    y = malloc(n * sizeof(double));
    z = malloc(n * sizeof(double));
    vx = malloc(n * sizeof(double));
    vy = malloc(n * sizeof(double));
    vz = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
    {
        m[i] = init[7 * i];
        x[i] = init[7 * i + 1];
        y[i] = init[7 * i + 2];
        z[i] = init[7 * i + 3];
        vx[i] = init[7 * i + 4];
        vy[i] = init[7 * i + 5];
        vz[i] = init[7 * i + 6];
    }
    free(init);

    steps = (long)ceil(tend / dt);
    f = malloc((size_t)3 * n * sizeof(double));
    double *fx = f, *fy = f + n, *fz = f + 2 * n;

    if (rank == 0)
    {
        out = fopen("out.csv", "w");
        if (!out)
        {
            perror("out.csv");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        write_row(0.0);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (long step = 0; step < steps; step++)
    {

        // этап 1: считаем свою долю сил
        for (int i = 0; i < 3 * n; i++)
            f[i] = 0.0;

        // циклическая раздача строк: процесс r берёт строки r, r + P, r + 2P, ...
        // строки с малым i тяжелее (больше пар), поэтому циклическая раздача выравнивает нагрузку.
        for (int i = rank; i < n; i += nprocs)
        {
            for (int j = i + 1; j < n; j++)
            {
                double dx = x[j] - x[i];
                double dy = y[j] - y[i];
                double dz = z[j] - z[i];
                double d2 = dx * dx + dy * dy + dz * dz;

                if (d2 < 1e-20)
                    continue;
                double d = sqrt(d2);
                if (d < 1e-12)
                    continue;

                double ff = G * m[i] * m[j] / (d2 * d);

                fx[i] += ff * dx;
                fy[i] += ff * dy;
                fz[i] += ff * dz;
                fx[j] -= ff * dx;
                fy[j] -= ff * dy;
                fz[j] -= ff * dz;
            }
        }

        // суммируем частичные силы со всех процессов
        // после этого у каждого процесса полный вектор сил (замена барьера)
        // Allreduce синхронизирует процессы, а разделяемой памяти больше нет.
        MPI_Allreduce(MPI_IN_PLACE, f, 3 * n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        // этап 2: двигаем тела
        for (int i = 0; i < n; i++)
        {
            if (m[i] > 1e-12)
            { // защита от деления на 0
                x[i] += vx[i] * dt;
                y[i] += vy[i] * dt;
                z[i] += vz[i] * dt;
                vx[i] += fx[i] / m[i] * dt;
                vy[i] += fy[i] / m[i] * dt;
                vz[i] += fz[i] / m[i] * dt;
            }
        }

        if (rank == 0 && (step + 1) % stride == 0)
            write_row((step + 1) * dt);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    double local = t1 - t0, tmax;
    MPI_Reduce(&local, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        fprintf(stderr, "n=%d, процессов=%d, шагов=%ld, время=%.6f с\n",
                n, nprocs, steps, tmax);
        fclose(out);
    }

    free(m);
    free(x);
    free(y);
    free(z);
    free(vx);
    free(vy);
    free(vz);
    free(f);

    MPI_Finalize();
    return 0;
}