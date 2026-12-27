import subprocess, sys, os
# usage: pin.py <hexmask> cmd...   (runs cmd with a CPU affinity mask, inherited by children)
r = subprocess.run(["cmd.exe", "/c", "start", "", "/b", "/wait", "/affinity", sys.argv[1]] + sys.argv[2:])
