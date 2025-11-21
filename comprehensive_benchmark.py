#!/usr/bin/env python3
"""
Comprehensive benchmark suite for Corrfunc:
1. Test with multiple dataset sizes (small, medium, large)
2. Compare with scipy cKDTree
3. Check OpenMP configuration
4. Profile execution

Author: Benchmark for MAP-Project
"""

from __future__ import print_function
import numpy as np
import time
import matplotlib.pyplot as plt
import sys
import os

# Import Corrfunc modules
try:
    from Corrfunc.theory import wp, xi, DDrppi
    from Corrfunc.io import read_catalog
    import Corrfunc
except ImportError:
    print("\nError: Corrfunc not installed properly!")
    sys.exit(1)


def generate_synthetic_data(N, boxsize=420.0, seed=42):
    """
    Generate synthetic galaxy data uniformly distributed in a box

    Parameters:
    -----------
    N : int
        Number of particles
    boxsize : float
        Size of the box
    seed : int
        Random seed for reproducibility

    Returns:
    --------
    x, y, z : arrays
        Particle positions
    """
    np.random.seed(seed)
    x = np.random.uniform(0, boxsize, N).astype(np.float32)
    y = np.random.uniform(0, boxsize, N).astype(np.float32)
    z = np.random.uniform(0, boxsize, N).astype(np.float32)
    return x, y, z


def benchmark_corrfunc_wp(x, y, z, boxsize, pimax, binfile, nthreads):
    """Benchmark Corrfunc wp function"""
    start = time.time()
    results = wp(boxsize=boxsize,
                 pimax=pimax,
                 nthreads=nthreads,
                 binfile=binfile,
                 X=x, Y=y, Z=z,
                 verbose=False,
                 output_rpavg=False)
    elapsed = time.time() - start
    return elapsed, results


def benchmark_scipy_pairs(x, y, z, rmax=20.0):
    """Benchmark scipy cKDTree for comparison"""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("scipy not available for comparison")
        return None

    # Create coordinate array
    coords = np.column_stack([x, y, z])

    # Build tree
    start = time.time()
    tree = cKDTree(coords)
    build_time = time.time() - start

    # Query pairs
    start = time.time()
    pairs = tree.query_pairs(rmax, output_type='ndarray')
    query_time = time.time() - start

    total_time = build_time + query_time

    return {
        'build_time': build_time,
        'query_time': query_time,
        'total_time': total_time,
        'n_pairs': len(pairs)
    }


def check_openmp_config():
    """Check OpenMP configuration"""
    print("\n" + "="*70)
    print("OPENMP CONFIGURATION CHECK")
    print("="*70)

    # Check if OpenMP is enabled
    try:
        import _countpairs
        config_info = _countpairs.get_config()
        print(f"\nCorrfunc Configuration:")
        for key, value in config_info.items():
            print(f"  {key}: {value}")
    except Exception as e:
        print(f"Could not retrieve config: {e}")

    # Check environment variables
    print("\nOpenMP Environment Variables:")
    omp_vars = ['OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_DYNAMIC']
    for var in omp_vars:
        value = os.environ.get(var, 'Not set')
        print(f"  {var}: {value}")


def plot_comprehensive_results(results_dict, output_file='comprehensive_benchmark.png'):
    """Create comprehensive visualization of all benchmark results"""

    fig = plt.figure(figsize=(16, 10))

    # Plot 1: Execution time vs dataset size for different thread counts
    ax1 = plt.subplot(2, 3, 1)
    for nthreads in results_dict['thread_counts']:
        times = [results_dict['size_scaling'][size][nthreads]
                for size in results_dict['dataset_sizes']]
        ax1.plot(results_dict['dataset_sizes'], times,
                marker='o', linewidth=2, label=f'{nthreads} threads')
    ax1.set_xlabel('Dataset Size (particles)', fontsize=11)
    ax1.set_ylabel('Time (seconds)', fontsize=11)
    ax1.set_title('Scaling with Dataset Size', fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Speedup for each dataset size
    ax2 = plt.subplot(2, 3, 2)
    for size in results_dict['dataset_sizes']:
        times = [results_dict['size_scaling'][size][nt]
                for nt in results_dict['thread_counts']]
        speedup = times[0] / np.array(times)
        ax2.plot(results_dict['thread_counts'], speedup,
                marker='s', linewidth=2, label=f'{size:,} particles')

    # Ideal speedup
    ideal = np.array(results_dict['thread_counts'])
    ax2.plot(results_dict['thread_counts'], ideal,
            'k--', linewidth=2, alpha=0.5, label='Ideal')
    ax2.set_xlabel('Number of Threads', fontsize=11)
    ax2.set_ylabel('Speedup', fontsize=11)
    ax2.set_title('Parallel Speedup by Dataset Size', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Efficiency
    ax3 = plt.subplot(2, 3, 3)
    for size in results_dict['dataset_sizes']:
        times = [results_dict['size_scaling'][size][nt]
                for nt in results_dict['thread_counts']]
        speedup = times[0] / np.array(times)
        efficiency = (speedup / np.array(results_dict['thread_counts'])) * 100
        ax3.plot(results_dict['thread_counts'], efficiency,
                marker='^', linewidth=2, label=f'{size:,} particles')
    ax3.axhline(y=100, color='k', linestyle='--', alpha=0.5, label='Ideal (100%)')
    ax3.set_xlabel('Number of Threads', fontsize=11)
    ax3.set_ylabel('Efficiency (%)', fontsize=11)
    ax3.set_title('Parallel Efficiency', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Corrfunc vs scipy comparison
    if results_dict.get('scipy_comparison'):
        ax4 = plt.subplot(2, 3, 4)
        sizes = list(results_dict['scipy_comparison'].keys())
        corrfunc_times = [results_dict['scipy_comparison'][s]['corrfunc'] for s in sizes]
        scipy_times = [results_dict['scipy_comparison'][s]['scipy'] for s in sizes]

        x_pos = np.arange(len(sizes))
        width = 0.35

        ax4.bar(x_pos - width/2, corrfunc_times, width, label='Corrfunc', alpha=0.8)
        ax4.bar(x_pos + width/2, scipy_times, width, label='scipy cKDTree', alpha=0.8)
        ax4.set_xlabel('Dataset Size (particles)', fontsize=11)
        ax4.set_ylabel('Time (seconds)', fontsize=11)
        ax4.set_title('Corrfunc vs scipy Performance', fontsize=12, fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels([f'{s:,}' for s in sizes], rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')

    # Plot 5: Speedup factor (Corrfunc vs scipy)
    if results_dict.get('scipy_comparison'):
        ax5 = plt.subplot(2, 3, 5)
        sizes = list(results_dict['scipy_comparison'].keys())
        speedup_factors = [results_dict['scipy_comparison'][s]['scipy'] /
                          results_dict['scipy_comparison'][s]['corrfunc']
                          for s in sizes]

        ax5.plot(sizes, speedup_factors, marker='o', linewidth=2, markersize=8, color='green')
        ax5.axhline(y=1, color='r', linestyle='--', alpha=0.5, label='Equal performance')
        ax5.set_xlabel('Dataset Size (particles)', fontsize=11)
        ax5.set_ylabel('Speedup Factor', fontsize=11)
        ax5.set_title('Corrfunc Speedup vs scipy', fontsize=12, fontweight='bold')
        ax5.set_xscale('log')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # Add text showing average speedup
        avg_speedup = np.mean(speedup_factors)
        ax5.text(0.05, 0.95, f'Avg Speedup: {avg_speedup:.2f}x',
                transform=ax5.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 6: Summary statistics
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    summary_text = "BENCHMARK SUMMARY\n" + "="*30 + "\n\n"

    # Best speedup
    best_speedup = 0
    best_config = ""
    for size in results_dict['dataset_sizes']:
        times = [results_dict['size_scaling'][size][nt]
                for nt in results_dict['thread_counts']]
        speedup = times[0] / times[-1]
        if speedup > best_speedup:
            best_speedup = speedup
            best_config = f"{size:,} particles, {results_dict['thread_counts'][-1]} threads"

    summary_text += f"Best Parallel Speedup:\n{best_speedup:.2f}x\n({best_config})\n\n"

    if results_dict.get('scipy_comparison'):
        avg_vs_scipy = np.mean([results_dict['scipy_comparison'][s]['scipy'] /
                               results_dict['scipy_comparison'][s]['corrfunc']
                               for s in sizes])
        summary_text += f"Avg vs scipy cKDTree:\n{avg_vs_scipy:.2f}x faster\n\n"

    # Largest dataset tested
    largest = max(results_dict['dataset_sizes'])
    summary_text += f"Largest Dataset:\n{largest:,} particles\n\n"

    # Time for largest with max threads
    max_threads = max(results_dict['thread_counts'])
    time_largest = results_dict['size_scaling'][largest][max_threads]
    summary_text += f"Time ({largest:,} particles,\n{max_threads} threads):\n{time_largest:.2f}s"

    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nComprehensive plot saved to: {output_file}")
    plt.close()


def main():
    print("="*70)
    print("COMPREHENSIVE CORRFUNC BENCHMARK SUITE")
    print("="*70)

    # Configuration
    boxsize = 420.0
    pimax = 40.0
    binfile = "/Users/arjun/Documents/MAP-Project/Corrfunc/theory/tests/bins"

    # Dataset sizes to test
    dataset_sizes = [100_000, 500_000, 1_000_000, 5_000_000]
    thread_counts = [1, 2, 4, 8]

    print(f"\nDataset sizes: {[f'{s:,}' for s in dataset_sizes]}")
    print(f"Thread counts: {thread_counts}")

    # Check OpenMP configuration
    check_openmp_config()

    # Storage for results
    results = {
        'dataset_sizes': dataset_sizes,
        'thread_counts': thread_counts,
        'size_scaling': {},
        'scipy_comparison': {}
    }

    # Test 1: Dataset size scaling with different thread counts
    print("\n" + "="*70)
    print("TEST 1: DATASET SIZE SCALING")
    print("="*70)

    for size in dataset_sizes:
        print(f"\n[Dataset: {size:,} particles]")
        print(f"  Generating data... ", end='', flush=True)
        x, y, z = generate_synthetic_data(size, boxsize)
        print(f"Done ({x.nbytes + y.nbytes + z.nbytes:,} bytes)")

        results['size_scaling'][size] = {}

        for nthreads in thread_counts:
            print(f"    Testing {nthreads} thread(s)... ", end='', flush=True)
            elapsed, _ = benchmark_corrfunc_wp(x, y, z, boxsize, pimax, binfile, nthreads)
            results['size_scaling'][size][nthreads] = elapsed
            print(f"{elapsed:.3f}s")

        # Calculate speedup for this size
        speedup = results['size_scaling'][size][1] / results['size_scaling'][size][thread_counts[-1]]
        print(f"    → Speedup (1 vs {thread_counts[-1]} threads): {speedup:.2f}x")

    # Test 2: Compare with scipy
    print("\n" + "="*70)
    print("TEST 2: CORRFUNC VS SCIPY CKDTREE")
    print("="*70)

    try:
        from scipy.spatial import cKDTree
        scipy_available = True
    except ImportError:
        print("\nscipy not available, skipping comparison")
        scipy_available = False

    if scipy_available:
        # Test with smaller datasets for scipy (it's slower)
        scipy_test_sizes = [10_000, 50_000, 100_000]

        for size in scipy_test_sizes:
            print(f"\n[Dataset: {size:,} particles]")
            x, y, z = generate_synthetic_data(size, boxsize)

            # Corrfunc (using 1 thread for fair comparison with scipy)
            print(f"  Corrfunc (1 thread)... ", end='', flush=True)
            corrfunc_time, _ = benchmark_corrfunc_wp(x, y, z, boxsize, pimax, binfile, 1)
            print(f"{corrfunc_time:.3f}s")

            # scipy
            print(f"  scipy cKDTree...       ", end='', flush=True)
            scipy_result = benchmark_scipy_pairs(x, y, z, rmax=20.0)
            if scipy_result:
                scipy_time = scipy_result['total_time']
                print(f"{scipy_time:.3f}s")

                speedup_factor = scipy_time / corrfunc_time
                print(f"    → Corrfunc is {speedup_factor:.2f}x faster")

                results['scipy_comparison'][size] = {
                    'corrfunc': corrfunc_time,
                    'scipy': scipy_time,
                    'speedup': speedup_factor
                }

    # Test 3: Print detailed analysis
    print("\n" + "="*70)
    print("DETAILED PERFORMANCE ANALYSIS")
    print("="*70)

    for size in dataset_sizes:
        print(f"\nDataset: {size:,} particles")
        print(f"  {'Threads':<10} {'Time (s)':<12} {'Speedup':<10} {'Efficiency (%)':<15}")
        print(f"  {'-'*50}")

        for nthreads in thread_counts:
            time_val = results['size_scaling'][size][nthreads]
            speedup = results['size_scaling'][size][1] / time_val
            efficiency = (speedup / nthreads) * 100
            print(f"  {nthreads:<10} {time_val:<12.3f} {speedup:<10.2f} {efficiency:<15.1f}")

    # Generate comprehensive plots
    print("\n" + "="*70)
    print("GENERATING VISUALIZATION")
    print("="*70)
    plot_comprehensive_results(results)

    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    print("\nKey Findings:")

    # Find best parallel performance
    best_speedup = 0
    best_size = 0
    for size in dataset_sizes:
        speedup = results['size_scaling'][size][1] / results['size_scaling'][size][thread_counts[-1]]
        if speedup > best_speedup:
            best_speedup = speedup
            best_size = size

    print(f"  • Best parallel speedup: {best_speedup:.2f}x ({best_size:,} particles)")

    if results['scipy_comparison']:
        avg_vs_scipy = np.mean([v['speedup'] for v in results['scipy_comparison'].values()])
        print(f"  • Average speedup vs scipy: {avg_vs_scipy:.2f}x")

    # Scaling efficiency
    largest_size = max(dataset_sizes)
    largest_speedup = results['size_scaling'][largest_size][1] / results['size_scaling'][largest_size][thread_counts[-1]]
    largest_efficiency = (largest_speedup / thread_counts[-1]) * 100
    print(f"  • Parallel efficiency (largest dataset): {largest_efficiency:.1f}%")

    print("\n" + "="*70)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print("="*70)


if __name__ == "__main__":
    main()
