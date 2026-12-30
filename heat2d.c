/* Final challenge: 2-D steady heat (Laplace) by Jacobi iteration.
 * 1-D row decomposition, MPI halo exchange, OpenMP over local rows.
 * Interior rows are updated while the halo messages are in flight.
 * usage: heat2d N ITERS    prints a checksum that must not depend on P */
#include <mpi.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define A(p,i,j) p[(size_t)(i) * m + (j)]

static double sweep(double *u, double *v, int m, int i0, int i1) {
    double d = 0.0;
#pragma omp parallel for reduction(max:d) schedule(static)
    for (int i = i0; i < i1; i++) {
        for (int j = 1; j < m - 1; j++) {
            double q = 0.25 * (A(u,i-1,j) + A(u,i+1,j) + A(u,i,j-1) + A(u,i,j+1));
            double e = fabs(q - A(u,i,j));
            if (e > d) d = e;
            A(v,i,j) = q;
        }
    }
    return d;
}

int main(int argc, char **argv) {
    int rank, size, prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = argc > 1 ? atoi(argv[1]) : 2048, iters = argc > 2 ? atoi(argv[2]) : 500, m = n + 2;
    int lo = (long)n * rank / size, hi = (long)n * (rank + 1) / size, nl = hi - lo;
    double *u = calloc((size_t)(nl + 2) * m, sizeof *u), *v = calloc((size_t)(nl + 2) * m, sizeof *v);
    if (rank == 0) for (int j = 0; j < m; j++) A(u,0,j) = A(v,0,j) = 100.0; /* hot top edge */

    int up = rank ? rank - 1 : MPI_PROC_NULL, dn = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    double diff = 0, gdiff = 0, tc = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();

    for (int k = 0; k < iters; k++) {
        MPI_Request r[4];
        MPI_Irecv(&A(u,0,0),    m, MPI_DOUBLE, up, 0, MPI_COMM_WORLD, &r[0]);
        MPI_Irecv(&A(u,nl+1,0), m, MPI_DOUBLE, dn, 1, MPI_COMM_WORLD, &r[1]);
        MPI_Isend(&A(u,1,0),    m, MPI_DOUBLE, up, 1, MPI_COMM_WORLD, &r[2]);
        MPI_Isend(&A(u,nl,0),   m, MPI_DOUBLE, dn, 0, MPI_COMM_WORLD, &r[3]);
        diff = sweep(u, v, m, 2, nl);
        double c = MPI_Wtime();
        MPI_Waitall(4, r, MPI_STATUSES_IGNORE);
        tc += MPI_Wtime() - c;
        diff = fmax(diff, sweep(u, v, m, 1, 2));
        if (nl > 1) diff = fmax(diff, sweep(u, v, m, nl, nl + 1));
        double *s = u; u = v; v = s;
    }

    MPI_Allreduce(&diff, &gdiff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double dt = MPI_Wtime() - t, tmax, tcm;
    MPI_Reduce(&dt, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tc, &tcm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* order-independent check: sum of the bit patterns of every interior cell */
    unsigned long long h = 0, gh;
    for (int i = 1; i <= nl; i++) for (int j = 1; j <= n; j++) {
        union { double d; unsigned long long b; } w = { A(u,i,j) };
        h += w.b * 2654435761ULL;
    }
    MPI_Reduce(&h, &gh, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
        printf("RESULT %d %d %d %d %.6f %.6f %.6e %016llx\n",
               size, omp_get_max_threads(), n, iters, tmax, tcm, gdiff, gh);

    free(u); free(v);
    MPI_Finalize();
    return 0;
}
