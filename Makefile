# Build everything (MSYS2 UCRT64 gcc + MS-MPI + CUDA 13.5 with MSVC host compiler on Windows)
CC=gcc
CFLAGS=-O3 -march=native -fopenmp
.PHONY: all cuda
all: seq.exe omp_diag.exe omp_skew.exe omp_tile.exe mpi_wave.exe mpi_hybrid.exe pingpong.exe cuda
seq.exe: src/seq.c src/common.h ; $(CC) $(CFLAGS) -o $@ $<
omp_diag.exe: src/omp_diag.c src/common.h ; $(CC) $(CFLAGS) -o $@ $<
omp_skew.exe: src/omp_diag.c src/common.h ; $(CC) $(CFLAGS) -DSKEW -o $@ $<
omp_tile.exe: src/omp_tile.c src/common.h ; $(CC) $(CFLAGS) -o $@ $<
mpi_wave.exe: src/mpi_wave.c src/common.h ; mpicc -O3 -march=native -o $@ $<
mpi_hybrid.exe: src/mpi_hybrid.c src/common.h ; mpicc -O3 -march=native -fopenmp -o $@ $<
pingpong.exe: src/pingpong.c ; mpicc -O3 -o $@ $<
cuda: ; powershell -NoProfile -Command "& cmd.exe /c .\build_cuda.bat"
