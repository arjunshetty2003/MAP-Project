#!/usr/bin/env python3
"""
Benchmark script to compare serial vs parallel computation performance in Corrfunc

Compares correlation function computation with different thread counts:
- Serial (1 thread)
- Parallel (2, 4, 8 threads)

Author: Benchmark for MAP-Project
"""

from __future__ import print_function
import numpy as np
import time
import matplotlib.pyplot as plt
from os.path import join as pjoin, dirname, abspath
import sys

# Import Corrfunc modules
try:
    from Corrfunc.theory import wp, xi, DDrppi
    from Corrfunc.io import read_catalog
except ImportError:
    print("\nError: Corrfunc not installed properly!")
    print("Please ensure you're in the virtual environment and Corrfunc is installed.")
    sys.exit(1)


def benchmark_wp(x, y, z, boxsize, pimax, binfile, nthreads):
    """
    Benchmark the wp (projected correlation function) with given number of threads

    Parameters:
    -----------
    x, y, z : arrays
        Galaxy positions
    boxsize : float
        Size of the simulation box
    pimax : float
        Maximum line-of-sight separation
    binfile : str
        Path to binfile
    nthreads : int
        Number of threads to use

    Returns:
    --------
    elapsed_time : float
        Time taken in seconds
    results : array
        Results from wp computation
    """
    start = time.time()
    results = wp(boxsize=boxsize,
                 pimax=pimax,
                 nthreads=nthreads,
                 binfile=binfile,
                 X=x, Y=y, Z=z,
                 verbose=False,
                 output_rpavg=True)
    end = time.time()
    elapsed_time = end - start

    return elapsed_time, results


def benchmark_xi(x, y, z, boxsize, binfile, nthreads):
    """
    Benchmark the xi (3D correlation function) with given number of threads

    Parameters:
    -----------
    x, y, z : arrays
        Galaxy positions
    boxsize : float
        Size of the simulation box
    binfile : str
        Path to binfile
    nthreads : int
        Number of threads to use

    Returns:
    --------
    elapsed_time : float
        Time taken in seconds
    results : array
        Results from xi computation
    """
    start = time.time()
    results = xi(boxsize=boxsize,
                 nthreads=nthreads,
                 binfile=binfile,
                 X=x, Y=y, Z=z,
                 verbose=False,
                 output_ravg=True)
    end = time.time()
    elapsed_time = end - start

    return elapsed_time, results


def benchmark_DDrppi(x, y, z, boxsize, pimax, binfile, nthreads):
    """
    Benchmark DDrppi with given number of threads

    Parameters:
    -----------
    x, y, z : arrays
        Galaxy positions
    boxsize : float
        Size of the simulation box
    pimax : float
        Maximum line-of-sight separation
    binfile : str
        Path to binfile
    nthreads : int
        Number of threads to use

    Returns:
    --------
    elapsed_time : float
        Time taken in seconds
    results : array
        Results from DDrppi computation
    """
    start = time.time()
    results = DDrppi(autocorr=1,
                     nthreads=nthreads,
                     pimax=pimax,
                     binfile=binfile,
                     X1=x, Y1=y, Z1=z,
                     periodic=True,
                     boxsize=boxsize,
                     verbose=False,
                     output_rpavg=True)
    end = time.time()
    elapsed_time = end - start

    return elapsed_time, results


def plot_speedup(thread_counts, times_dict, output_file='speedup_comparison.png'):
    """
    Create speedup plots comparing serial vs parallel performance

    Parameters:
    -----------
    thread_counts : list
        List of thread counts used
    times_dict : dict
        Dictionary with function names as keys and timing arrays as values
    output_file : str
        Output filename for the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Execution time vs threads
    for func_name, times in times_dict.items():
        ax1.plot(thread_counts, times, marker='o', linewidth=2, markersize=8, label=func_name)

    ax1.set_xlabel('Number of Threads', fontsize=12)
    ax1.set_ylabel('Execution Time (seconds)', fontsize=12)
    ax1.set_title('Execution Time vs Thread Count', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(thread_counts)

    # Plot 2: Speedup vs threads
    for func_name, times in times_dict.items():
        speedup = times[0] / np.array(times)  # speedup relative to 1 thread
        ax2.plot(thread_counts, speedup, marker='s', linewidth=2, markersize=8, label=func_name)

    # Add ideal speedup line
    ideal_speedup = np.array(thread_counts)
    ax2.plot(thread_counts, ideal_speedup, 'k--', linewidth=2, alpha=0.5, label='Ideal Speedup')

    ax2.set_xlabel('Number of Threads', fontsize=12)
    ax2.set_ylabel('Speedup (relative to 1 thread)', fontsize=12)
    ax2.set_title('Parallel Speedup', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(thread_counts)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nSpeedup plot saved to: {output_file}")
    plt.close()


def main():
    print("="*70)
    print("Serial vs Parallel Computation Benchmark for Corrfunc")
    print("="*70)

    # Load sample data
    print("\n[1/5] Loading galaxy catalog...")
    try:
        x, y, z = read_catalog()
        print(f"      Loaded {len(x):,} galaxies")
    except Exception as e:
        print(f"Error loading catalog: {e}")
        sys.exit(1)

    # Setup parameters
    boxsize = 420.0
    pimax = 40.0

    # Get binfile path
    # Use the bins file from the Corrfunc source directory
    binfile = "/Users/arjun/Documents/MAP-Project/Corrfunc/theory/tests/bins"
    if not abspath(binfile):
        # Fallback: create bins on the fly
        binfile = None
    print(f"      Using binfile: {binfile}")

    # Thread counts to test
    thread_counts = [1, 2, 4, 8]
    print(f"\n[2/5] Thread counts to test: {thread_counts}")

    # Storage for results
    times_wp = []
    times_xi = []
    times_DDrppi = []

    # Run benchmarks
    print("\n[3/5] Running benchmarks...")
    print("-"*70)

    for nthreads in thread_counts:
        print(f"\n  Testing with {nthreads} thread(s)...")

        # Benchmark wp
        print(f"    - wp(rp): ", end='', flush=True)
        time_wp, _ = benchmark_wp(x, y, z, boxsize, pimax, binfile, nthreads)
        times_wp.append(time_wp)
        print(f"{time_wp:.3f}s")

        # Benchmark xi
        print(f"    - xi(r):  ", end='', flush=True)
        time_xi, _ = benchmark_xi(x, y, z, boxsize, binfile, nthreads)
        times_xi.append(time_xi)
        print(f"{time_xi:.3f}s")

        # Benchmark DDrppi
        print(f"    - DDrppi: ", end='', flush=True)
        time_DDrppi, _ = benchmark_DDrppi(x, y, z, boxsize, pimax, binfile, nthreads)
        times_DDrppi.append(time_DDrppi)
        print(f"{time_DDrppi:.3f}s")

    print("\n" + "-"*70)

    # Calculate and display speedups
    print("\n[4/5] Performance Analysis")
    print("="*70)

    times_dict = {
        'wp(rp)': times_wp,
        'xi(r)': times_xi,
        'DDrppi': times_DDrppi
    }

    for func_name, times in times_dict.items():
        print(f"\n{func_name}:")
        print(f"  {'Threads':<10} {'Time (s)':<12} {'Speedup':<10} {'Efficiency (%)':<15}")
        print(f"  {'-'*50}")

        for i, (nthreads, time_val) in enumerate(zip(thread_counts, times)):
            speedup = times[0] / time_val
            efficiency = (speedup / nthreads) * 100
            print(f"  {nthreads:<10} {time_val:<12.3f} {speedup:<10.2f} {efficiency:<15.1f}")

    # Create visualization
    print(f"\n[5/5] Generating speedup plots...")
    try:
        plot_speedup(thread_counts, times_dict)
    except Exception as e:
        print(f"      Warning: Could not create plot: {e}")
        print("      (matplotlib might not be installed)")

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    for func_name, times in times_dict.items():
        serial_time = times[0]
        parallel_time = times[-1]  # Last entry (highest thread count)
        max_speedup = serial_time / parallel_time
        print(f"\n{func_name}:")
        print(f"  Serial time (1 thread):    {serial_time:.3f}s")
        print(f"  Parallel time ({thread_counts[-1]} threads): {parallel_time:.3f}s")
        print(f"  Maximum speedup:           {max_speedup:.2f}x")
        print(f"  Time saved:                {serial_time - parallel_time:.3f}s ({((serial_time - parallel_time)/serial_time)*100:.1f}%)")

    print("\n" + "="*70)
    print("Benchmark completed successfully!")
    print("="*70)


if __name__ == "__main__":
    main()
