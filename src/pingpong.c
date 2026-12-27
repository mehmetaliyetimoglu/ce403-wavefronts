/* Ping-pong microbenchmark between rank 0 and rank 1: prints  n_bytes  time_per_one_way_seconds */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r; MPI_Comm_rank(MPI_COMM_WORLD, &r);
    size_t maxn = 16u << 20; char *buf = (char *)malloc(maxn); memset(buf, 1, maxn);
    for (size_t n = 1; n <= maxn; n *= 2) {
        int reps = n < 4096 ? 20000 : n < (1u << 20) ? 2000 : 200;
        for (int w = 0; w < 2; w++) {            /* w==0 warm-up, w==1 measured */
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int k = 0; k < reps; k++) {
                if (r == 0) { MPI_Send(buf, (int)n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                              MPI_Recv(buf, (int)n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else if (r == 1) { MPI_Recv(buf, (int)n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                                   MPI_Send(buf, (int)n, MPI_CHAR, 0, 0, MPI_COMM_WORLD); }
            }
            double t = (MPI_Wtime() - t0) / (2.0 * reps);
            if (w && r == 0) printf("%zu %.9e\n", n, t);
        }
    }
    MPI_Finalize(); return 0;
}
