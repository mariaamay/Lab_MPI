#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

// Вычисление размеров частей и смещений
void BuildParts(int total, int parts, int *sizes, int *starts)
{
    int start = 0;

    for (int part = 0; part < parts; part++) {
        sizes[part] = total / parts;

        if (part < total % parts)
            sizes[part]++;

        starts[part] = start;
        start += sizes[part];
    }
}

// Распределение матрицы по строкам
int *ScatterRows(int *matrix, int columns,
                 int *sizes, int *starts, MPI_Comm group)
{
    int comm_sz, my_rank;

    MPI_Comm_rank(group, &my_rank);
    MPI_Comm_size(group, &comm_sz);

    int counts[comm_sz];
    int offsets[comm_sz];

    for (int process = 0; process < comm_sz; process++)
    {
        counts[process] = sizes[process] * columns;
        offsets[process] = starts[process] * columns;
    }

    int *local_matrix = calloc(counts[my_rank], sizeof(int));

    MPI_Scatterv(
        matrix, // исходная матрица
        counts, // сколько элементов отправить каждому процессу
        offsets, // с какого индекса отправлять
        MPI_INT, // тип отправляемых данных
        local_matrix, // куда записать полученные элементы
        counts[my_rank], // сколько элементов получить
        MPI_INT, // тип получаемых данных
        0, // процесс который отправляет
        group // коммуникатор
    );

    return local_matrix;
}

// Распределение матрицы по столбцам
int *ScatterColumns(int *matrix, int rows, int columns,
                    int *sizes, int *starts, MPI_Comm group)
{
    int my_rank;

    MPI_Comm_rank(group, &my_rank);

    int local_columns = sizes[my_rank];

    int *local_matrix = calloc(
        local_columns ? rows * local_columns : 1, sizeof(int)); // на случай если процессов больше, чем столбцов

    for (int row = 0; row < rows; row++) {
        int *source = NULL;

        if (my_rank == 0)
            source = matrix + row * columns;

        MPI_Scatterv(
            source, // начало текущей строки
            sizes, // сколько столбцов какому
            starts, // с какого столбца брать
            MPI_INT, 
            local_matrix + row * local_columns, // куда записывать
            local_columns, // сколько элементов принять
            MPI_INT,
            0, // отправляющий процесс
            group
        );
    }

    return local_matrix;
}

// Умножение матрицы на вектор
void MatVecMult(int *matrix, int *vector, int *result,
                int rows, int columns)
{
    for (int row = 0; row < rows; row++)
    {
        for (int column = 0; column < columns; column++)
        {
            result[row] += matrix[row * columns + column]
                           * vector[column];
        }
    }
}

// Вывод результата и времени выполнения
void PrintResult(const char *name, int *result,
                 int rows, double start)
{
    double time = MPI_Wtime() - start;
    double max_time;

    // находим максимальное время процесса
    MPI_Reduce(&time, &max_time, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    int my_rank;

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    if (my_rank == 0) {
        printf("%s  %.9f с\n", name, max_time);

        for (int row = 0; row < rows; row++)
            printf("%d ", result[row]);

        printf("\n");
    }
}

// 1. Разбиение по строкам
void ByRows(int *matrix, int *vector, int *result,
            int rows, int columns, int my_rank, int comm_sz)
{
    int sizes[comm_sz];
    int starts[comm_sz];

    BuildParts(rows, comm_sz, sizes, starts);

    int *local_matrix = ScatterRows(matrix, columns,
                                    sizes, starts,
                                    MPI_COMM_WORLD);

    int *local_result = calloc(sizes[my_rank], sizeof(int));

    // нужен, чтобы все процессы закончили получение данных 
    // и выделение памяти перед началом замера времени
    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    MatVecMult(local_matrix, vector, local_result,
               sizes[my_rank], columns);

    MPI_Gatherv(local_result, sizes[my_rank], MPI_INT,
                result, sizes, starts,
                MPI_INT, 0, MPI_COMM_WORLD);

    PrintResult("По строкам", result, rows, start);

    free(local_matrix);
    free(local_result);
}

// 2. Разбиение по столбцам
void ByColumns(int *matrix, int *vector, int *result,
               int rows, int columns, int my_rank, int comm_sz)
{
    int sizes[comm_sz];
    int starts[comm_sz];

    BuildParts(columns, comm_sz, sizes, starts);

    int *local_matrix = ScatterColumns(matrix, rows, columns,
                                       sizes, starts,
                                       MPI_COMM_WORLD);

    int *partial_sums = calloc(rows, sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD); 

    double start = MPI_Wtime();

    MatVecMult(local_matrix, &vector[starts[my_rank]],
        partial_sums, rows, sizes[my_rank]);

    MPI_Reduce(partial_sums, result, rows, MPI_INT,
               MPI_SUM, 0, MPI_COMM_WORLD);

    PrintResult("По столбцам", result, rows, start);

    free(local_matrix);
    free(partial_sums);
}

// 3. Разбиение по блокам
void ByBlocks(int *matrix, int *vector, int *result,
              int rows, int columns, int my_rank, int comm_sz)
{
    int grid[2] = {0, 0};

    MPI_Dims_create(comm_sz, 2, grid); // размеры сетки процессов

    int process_row = my_rank / grid[1];
    int process_column = my_rank % grid[1];

    // Создание групп процессов по строкам и столбцам
    MPI_Comm row_group, column_group;

    MPI_Comm_split(
        MPI_COMM_WORLD, // исходный коммуникатор
        process_row, // по чему объединяем
        process_column, // в каком порядке нумеруем
        &row_group // новый коммуникатор
    );

    MPI_Comm_split(
        MPI_COMM_WORLD, 
        process_column,
        process_row, 
        &column_group
    );

    int row_sizes[grid[0]]; // кол-во строк матрицы в блоке
    int row_starts[grid[0]]; // индекс первой строки блока

    int column_sizes[grid[1]]; // кол-во столбцов матрицы в блоке
    int column_starts[grid[1]]; // индекс первого столбца блока

    BuildParts(rows, grid[0], row_sizes, row_starts);
    BuildParts(columns, grid[1], column_sizes, column_starts);

    int local_rows = row_sizes[process_row];
    int local_columns = column_sizes[process_column];

    // Распределение строк
    int *full_rows = NULL;

    if (process_column == 0) {
        full_rows = ScatterRows(
            matrix, 
            columns,
            row_sizes, 
            row_starts,
            column_group
        );
    }

    // Распределение столбцов
    int *block = ScatterColumns(
        full_rows, 
        local_rows, 
        columns,                 
        column_sizes, 
        column_starts,
        row_group
    );

    free(full_rows);

    int *partial_sums = calloc(local_rows, sizeof(int));
    int *row_sums = calloc(local_rows, sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    // Умножение блока на соответствующую часть вектора
    MatVecMult(block, vector + column_starts[process_column],
               partial_sums, local_rows, local_columns);

    // Суммирование результатов по строкам сетки
    MPI_Reduce(partial_sums, row_sums, local_rows,
               MPI_INT, MPI_SUM, 0, row_group);

    // Сбор итогового вектора
    if (process_column == 0) {
        MPI_Gatherv(
            row_sums, 
            local_rows, 
            MPI_INT,
            result, 
            row_sizes, 
            row_starts,
            MPI_INT, 
            0, 
            column_group
        );
    }

    PrintResult("По блокам", result, rows, start);

    free(block);
    free(partial_sums);
    free(row_sums);

    MPI_Comm_free(&row_group);
    MPI_Comm_free(&column_group);
}

int main() {
    MPI_Init(NULL, NULL);

    int comm_sz, my_rank;
    int rows, columns;

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    if (my_rank == 0) {
        printf("Введите количество строк и столбцов\n");

        if (scanf("%d%d", &rows, &columns) != 2 ||
            rows <= 0 || columns <= 0)
        {
            MPI_Abort(MPI_COMM_WORLD, 1); // аварийно завершаем все процессы
        }
    }

    MPI_Bcast(&rows, 1, MPI_INT, 0, MPI_COMM_WORLD); // рассылаем размеры матрицы всем процессам
    MPI_Bcast(&columns, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int *matrix = NULL;
    int *result = NULL;
    int *vector = calloc(columns, sizeof(int));

    if (my_rank == 0) {
        matrix = calloc(rows * columns, sizeof(int)); // память под полную матрицу нужна только 0 процессу - экономия памяти
        result = calloc(rows, sizeof(int)); // результат будем собирать на 0 процессе

        // Заполнение матрицы
        for (int index = 0; index < rows * columns; index++)
        matrix[index] = rand() % 10;

        // Заполнение вектора
        for (int column = 0; column < columns; column++)
        vector[column] = rand() % 10;
    }

    MPI_Bcast(vector, columns, MPI_INT, 0, MPI_COMM_WORLD);

    ByRows(matrix, vector, result,
           rows, columns, my_rank, comm_sz);

    ByColumns(matrix, vector, result,
              rows, columns, my_rank, comm_sz);

    ByBlocks(matrix, vector, result,
             rows, columns, my_rank, comm_sz);

    free(matrix);
    free(vector);
    free(result);

    MPI_Finalize();

    return 0;
}