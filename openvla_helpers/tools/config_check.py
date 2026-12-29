import os
import psutil
import multiprocessing

# Check CPU information
logical_cpus = os.cpu_count()  # Total logical cores (includes hyperthreading)
physical_cpus = psutil.cpu_count(logical=False)  # Physical cores only

print(f"Logical CPUs: {logical_cpus}")
print(f"Physical CPUs: {physical_cpus}")
print(f"CPU percent: {psutil.cpu_percent(interval=1)}%")

# Recommended setting: use physical cores or slightly less to avoid overload
recommended_threads = max(1, physical_cpus - 1) if physical_cpus else max(1, logical_cpus // 2)
print(f"\nRecommended OMP_NUM_THREADS: {recommended_threads}")