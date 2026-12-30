# NHE2530 Lab 9 Final Challenge — Hybrid MPI/OpenMP 2D Heat Equation Solver

## Overview
`heat2d.c` solves the 2D steady-state Laplace equation ($\nabla^2 T = 0$) on an $N \times N$ square plate using 5-point Jacobi relaxation with Dirichlet boundary conditions ($T_{\text{top}} = 100.0$, other edges $0.0$).

## Parallel Strategy
- **MPI 1D Row Decomposition:** Contiguous row slabs partitioned across ranks with one ghost (halo) row above and below.
- **Communication–Computation Overlap:** Non-blocking `MPI_Irecv`/`MPI_Isend` halo transfers run concurrently with interior row updates (`sweep(u, v, m, 2, nl)`), followed by `MPI_Waitall` and boundary row updates.
- **OpenMP Threading (`MPI_THREAD_FUNNELED`):** Only the main thread invokes MPI while OpenMP threads parallelise local row sweeps with `reduction(max:d)` and `schedule(static)`.
- **Bit-Exact Verification:** Computes an order-independent 64-bit unsigned modular checksum of every interior cell's IEEE-754 bit pattern via `MPI_Reduce(..., MPI_SUM)`, guaranteeing identical results regardless of `(P, T)`.

## Build and Run
```bash
make

# 256 x 256 grid, 12,000 iterations (example: 2 MPI ranks x 2 OpenMP threads)
OMP_NUM_THREADS=2 mpirun -np 2 --hostfile hosts -x OMP_NUM_THREADS --map-by ppr:1:node:PE=2 ./heat2d 256 12000

# 2048 x 2048 grid, 200 iterations (example: 4 MPI ranks x 1 OpenMP thread)
OMP_NUM_THREADS=1 mpirun -np 4 --hostfile hosts -x OMP_NUM_THREADS ./heat2d 2048 200
```

## Summary Results (3-Run Means)
| Config ($P \times T$) | $256^2$ Time (s) | $256^2$ Speed-up | $256^2$ Eff. | $2048^2$ Time (s) | $2048^2$ Speed-up | $2048^2$ Eff. |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 1 | 0.452 | 1.00 | 1.00 | 0.783 | 1.00 | 1.00 |
| 1 × 2 | 0.332 | 1.36 | 0.68 | 0.446 | 1.75 | 0.88 |
| 2 × 1 | 0.284 | 1.59 | 0.80 | 0.445 | 1.76 | 0.88 |
| 2 × 2 | 0.283 | 1.60 | 0.40 | 0.308 | 2.54 | 0.64 |
| 4 × 1 | 0.189 | 2.39 | 0.60 | 0.300 | 2.61 | 0.65 |

- Verified checksums: `097916329c340139` ($256^2$, 12,000 iters) and `b884fb198387312c` ($2048^2$, 200 iters) across all 15 runs per grid.
