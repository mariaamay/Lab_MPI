#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void InitMatrix(double* mat, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n * n; ++i) {
        mat[i] = (double)(rand() % 10);
    }
}

void MatMultSeq(const double* A, const double* B, double* C, int n) {
    for (int i = 0; i < n * n; ++i)
        C[i] = 0.0;

    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a_ik = A[i * n + k];
            for (int j = 0; j < n; ++j) {
                C[i * n + j] += a_ik * B[k * n + j];
            }
        }
    }
}

void BlockMultAdd(const double* A, const double* B, double* C, int bs) {
    for (int i = 0; i < bs; ++i) {
        for (int k = 0; k < bs; ++k) {
            double a_ik = A[i * bs + k];
            for (int j = 0; j < bs; ++j) {
                C[i * bs + j] += a_ik * B[k * bs + j];
            }
        }
    }
}

void PackBlocks(const double* mat, double* buf, int n, int q, int bs) {
    int idx = 0;
    for (int bi = 0; bi < q; ++bi) {
        for (int bj = 0; bj < q; ++bj) {
            for (int i = 0; i < bs; ++i) {
                for (int j = 0; j < bs; ++j) {
                    buf[idx++] = mat[(bi * bs + i) * n + (bj * bs + j)];
                }
            }
        }
    }
}

void UnpackBlocks(const double* buf, double* mat, int n, int q, int bs) {
    int idx = 0;
    for (int bi = 0; bi < q; ++bi) {
        for (int bj = 0; bj < q; ++bj) {
            for (int i = 0; i < bs; ++i) {
                for (int j = 0; j < bs; ++j) {
                    mat[(bi * bs + i) * n + (bj * bs + j)] = buf[idx++];
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int my_rank, comm_sz;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    if (argc < 2) {
        if (my_rank == 0)
            printf("Usage: %s <n>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int n = atoi(argv[1]);
    int q = (int)sqrt(comm_sz);

    if (q * q != comm_sz || n <= 0 || n % q != 0) {
        if (my_rank == 0)
            printf("Error: p must be q^2 and n must be divisible by q\n");
        MPI_Finalize();
        return 1;
    }

    int bs = n / q;
    int block_elems = bs * bs;

    int dims[2] = {q, q};
    int periods[2] = {1, 1};
    MPI_Comm grid_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid_comm);

    int grid_rank;
    int coords[2];
    MPI_Comm_rank(grid_comm, &grid_rank);
    MPI_Cart_coords(grid_comm, grid_rank, 2, coords);
    int row = coords[0];
    int col = coords[1];

    double* A = NULL;
    double* B = NULL;
    double* C_par = NULL;
    double* C_seq = NULL;
    double* send_A = NULL;
    double* send_B = NULL;
    double* recv_C = NULL;

    double time_seq = 0.0;

    if (grid_rank == 0) {
        A = malloc(n * n * sizeof(double));
        B = malloc(n * n * sizeof(double));
        C_seq = malloc(n * n * sizeof(double));
        send_A = malloc(n * n * sizeof(double));
        send_B = malloc(n * n * sizeof(double));

        InitMatrix(A, n, 42);
        InitMatrix(B, n, 123);

        double t0 = MPI_Wtime();
        MatMultSeq(A, B, C_seq, n);
        time_seq = MPI_Wtime() - t0;

        PackBlocks(A, send_A, n, q, bs);
        PackBlocks(B, send_B, n, q, bs);
        free(A);
        free(B);
    }

    double* local_A = malloc(block_elems * sizeof(double));
    double* local_B = malloc(block_elems * sizeof(double));
    double* local_C = calloc(block_elems, sizeof(double));

    MPI_Scatter(send_A, block_elems, MPI_DOUBLE,
                local_A, block_elems, MPI_DOUBLE, 0, grid_comm);
    MPI_Scatter(send_B, block_elems, MPI_DOUBLE,
                local_B, block_elems, MPI_DOUBLE, 0, grid_comm);

    if (grid_rank == 0) {
        free(send_A);
        free(send_B);
    }

    MPI_Barrier(grid_comm);
    double start_par = MPI_Wtime();

    int src, dst;
    if (row > 0) {
        MPI_Cart_shift(grid_comm, 1, -row, &src, &dst);
        MPI_Sendrecv_replace(local_A, block_elems, MPI_DOUBLE,
                             dst, 0, src, 0, grid_comm, MPI_STATUS_IGNORE);
    }
    if (col > 0) {
        MPI_Cart_shift(grid_comm, 0, -col, &src, &dst);
        MPI_Sendrecv_replace(local_B, block_elems, MPI_DOUBLE,
                             dst, 1, src, 1, grid_comm, MPI_STATUS_IGNORE);
    }

    int src_a, dst_a, src_b, dst_b;
    MPI_Cart_shift(grid_comm, 1, -1, &src_a, &dst_a);
    MPI_Cart_shift(grid_comm, 0, -1, &src_b, &dst_b);

    for (int step = 0; step < q; ++step) {
        BlockMultAdd(local_A, local_B, local_C, bs);

        if (step < q - 1) {
            MPI_Sendrecv_replace(local_A, block_elems, MPI_DOUBLE,
                                 dst_a, 0, src_a, 0, grid_comm, MPI_STATUS_IGNORE);
            MPI_Sendrecv_replace(local_B, block_elems, MPI_DOUBLE,
                                 dst_b, 1, src_b, 1, grid_comm, MPI_STATUS_IGNORE);
        }
    }

    MPI_Barrier(grid_comm);
    double time_par = MPI_Wtime() - start_par;

    if (grid_rank == 0)
        recv_C = malloc(n * n * sizeof(double));

    MPI_Gather(local_C, block_elems, MPI_DOUBLE,
               recv_C, block_elems, MPI_DOUBLE, 0, grid_comm);

    if (grid_rank == 0) {
        C_par = malloc(n * n * sizeof(double));
        UnpackBlocks(recv_C, C_par, n, q, bs);
        free(recv_C);

        double max_diff = 0.0;
        for (int i = 0; i < n * n; ++i) {
            double diff = fabs(C_seq[i] - C_par[i]);
            if (diff > max_diff)
                max_diff = diff;
        }

        double speedup = time_seq / time_par;
        double efficiency = speedup / comm_sz;

        printf("n = %d, p = %d (%dx%d)\n", n, comm_sz, q, q);
        printf("seq time: %.6f\n", time_seq);
        printf("par time: %.6f\n", time_par);
        printf("speedup: %.4f\n", speedup);
        printf("efficiency: %.4f\n", efficiency);
        printf("max diff: %e\n", max_diff);

        free(C_par);
        free(C_seq);
    }

    free(local_A);
    free(local_B);
    free(local_C);
    MPI_Comm_free(&grid_comm);
    MPI_Finalize();
    return 0;
}