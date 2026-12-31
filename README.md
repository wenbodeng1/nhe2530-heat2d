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

## Summary Results (3-Run Means, VMware Fusion 3-Node Ubuntu 24.04 ARM64 Cluster)
| Config ($P \times T$) | $256^2$ Time (s) | $256^2$ Halo (%) | $256^2$ Speed-up | $2048^2$ Time (s) | $2048^2$ Halo (%) | $2048^2$ Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 1 | 0.369 | 0.2% | 1.00× | 0.463 | 0.0% | 1.00× |
| 1 × 2 | 0.215 | 0.3% | 1.72× | 0.251 | 0.0% | 1.85× |
| 2 × 1 | 0.951 | 77.5% | 0.39× | 0.667 | 50.0% | 0.69× |
| 2 × 2 | 1.925 | 81.4% | 0.19× | 0.357 | 20.8% | 1.30× |
| 4 × 1 | 10.413 | 98.5% | 0.04× | 0.491 | 45.5% | 0.94× |

- **Cluster:** 3-node VMware Fusion 26.5.0 cluster (`headnode` 4 vCPUs / 4 GiB, `compute-node1` & `compute-node2` 2 vCPUs / 2 GiB each, Ubuntu Server 24.04.3 LTS ARM64, Open MPI 4.1.6, GCC 13.3.0, Slurm 23.11.4, NAT `vmnet8` `172.16.143.0/24`).
- **Key Finding:** On real virtualised Ethernet (`vmnet8`, ~0.5 ms RTT), hybrid `2 × 2` outperforms pure MPI `4 × 1` by **5.41×** on $256^2$ (latency-bound) and **1.37×** on $2048^2$ (bandwidth-bound) by halving inter-node halo exchanges.
- **Bit-Exact Verification:** Identical 64-bit IEEE-754 checksums `097916329c340139` ($256^2$, 12,000 steps) and `b884fb198387312c` ($2048^2$, 200 steps) across all 15 `mpirun` runs per grid plus Slurm `srun --mpi=pmix` verification.
