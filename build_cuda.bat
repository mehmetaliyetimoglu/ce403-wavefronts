@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 -arch=sm_89 -lineinfo -o cuda_sw.exe src\cuda_sw.cu
nvcc -O3 -arch=sm_89 -lineinfo -DSKEW -o cuda_skew.exe src\cuda_sw.cu
