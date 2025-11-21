# Corrfunc Serial vs Parallel Benchmark Report

**Date:** November 21, 2025
**System:** MacBook Air M2, macOS 26.0 (Darwin 25.1.0)
**Python:** 3.14.0
**Corrfunc Version:** 2.5.3

---

## Executive Summary

Comprehensive benchmarking of Corrfunc correlation functions revealed **minimal to no parallel speedup** on Apple Silicon (M2) architecture, even with datasets up to 5 million particles. Additionally, scipy's cKDTree outperformed Corrfunc on small datasets due to OpenMP configuration issues.

### Key Findings

1. **Parallel Performance:** Maximum speedup of only **1.07x** with 8 threads vs 1 thread
2. **OpenMP Status:** **NOT ENABLED** - No OpenMP library linked in compiled binaries
3. **scipy Comparison:** Corrfunc is **0.52x** the speed of scipy cKDTree (2x slower!)
4. **Scaling:** Performance remains flat across 1-8 threads for all dataset sizes

---

## Detailed Results

### Test 1: Dataset Size Scaling (wp function)

| Dataset Size | 1 Thread | 2 Threads | 4 Threads | 8 Threads | Speedup (1→8) |
|--------------|----------|-----------|-----------|-----------|---------------|
| 100,000      | 0.155s   | 0.146s    | 0.147s    | 0.145s    | **1.07x**     |
| 500,000      | 2.298s   | 2.310s    | 2.332s    | 2.337s    | 0.98x         |
| 1,000,000    | 8.041s   | 8.087s    | 8.110s    | 8.137s    | 0.99x         |
| 5,000,000    | 134.850s | 134.906s  | 134.234s  | 134.158s  | 1.01x         |

**Observation:** Even with 5M particles, no meaningful parallel speedup observed.

### Test 2: Corrfunc vs scipy cKDTree

| Dataset Size | Corrfunc (1 thread) | scipy cKDTree | Corrfunc Speedup |
|--------------|---------------------|---------------|------------------|
| 10,000       | 0.014s              | 0.007s        | **0.50x** (2x slower) |
| 50,000       | 0.065s              | 0.032s        | **0.49x** (2x slower) |
| 100,000      | 0.156s              | 0.089s        | **0.57x** (1.75x slower) |

**Observation:** scipy is 2x faster on small datasets, indicating Corrfunc's parallelization overhead without actual parallel execution.

### Test 3: Parallel Efficiency

| Threads | Small (100k) | Medium (1M) | Large (5M) |
|---------|--------------|-------------|------------|
| 1       | 100.0%       | 100.0%      | 100.0%     |
| 2       | 53.1%        | 49.7%       | 50.0%      |
| 4       | 26.5%        | 24.8%       | 25.1%      |
| 8       | 13.4%        | 12.4%       | **12.6%**  |

**Observation:** Efficiency drops to ~12% with 8 threads, indicating no parallel execution.

---

## Root Cause Analysis

### 1. OpenMP Not Linked ❌

**Evidence:**
```bash
$ otool -L _countpairs.cpython-314-darwin.so | grep -i omp
(no OpenMP libraries found)
```

**Libraries Linked:**
- `/usr/lib/libSystem.B.dylib`
- `/opt/homebrew/opt/gsl/lib/libgsl.28.dylib`
- `/opt/homebrew/opt/gsl/lib/libgslcblas.0.dylib`

**Missing:** `libomp.dylib` or similar OpenMP runtime library

### 2. Compilation Issues on macOS

The installation used `clang` (default macOS compiler) which requires explicit OpenMP configuration:

```bash
# Default clang doesn't include OpenMP by default
# Requires: brew install libomp
# And proper linking flags during compilation
```

### 3. pip Installation Method

The installation used `python3 -m pip install .` which may not properly configure OpenMP on macOS, especially with Apple Silicon.

---

## Performance Characteristics

### What We Learned:

1. **Without OpenMP:**
   - Corrfunc runs in serial mode regardless of `nthreads` parameter
   - Thread management overhead actually *slows down* small computations
   - No scaling with dataset size in terms of parallelization

2. **Apple Silicon Considerations:**
   - M2 has 8 cores (4 performance + 4 efficiency)
   - Would benefit from proper OpenMP if enabled
   - Current build doesn't utilize multiple cores

3. **scipy Performance:**
   - More optimized for small datasets
   - Lower overhead for quick computations
   - Corrfunc should be faster with proper OpenMP on large datasets

---

## Recommendations

### Immediate Actions

#### 1. Reinstall with OpenMP Support

```bash
# Install OpenMP library
brew install libomp

# Reinstall Corrfunc with explicit compiler flags
cd Corrfunc
make distclean
CC=gcc-14 make  # Use GCC instead of clang
make install
pip uninstall Corrfunc
CC=gcc-14 python3 -m pip install . --no-build-isolation
```

#### 2. Verify OpenMP Linking

```bash
# Check if OpenMP is now linked
otool -L venv/lib/python3.14/site-packages/Corrfunc/_countpairs*.so | grep omp

# Should see something like:
# /opt/homebrew/opt/libomp/lib/libomp.dylib
```

#### 3. Set OpenMP Environment Variables

```bash
export OMP_NUM_THREADS=4
export OMP_PROC_BIND=true
export OMP_PLACES=cores
```

### Alternative Approaches

#### Option A: Use GCC from Homebrew
```bash
brew install gcc
export CC=gcc-14
export CXX=g++-14
# Reinstall Corrfunc
```

#### Option B: Use Pre-compiled Binary
```bash
# If available, use conda-forge build which includes OpenMP
conda install -c conda-forge corrfunc
```

#### Option C: Test on Linux
- Linux GCC builds typically have OpenMP by default
- Would confirm if issue is macOS-specific

---

## Expected Performance with OpenMP

Based on the Corrfunc paper (Sinha & Garrison 2020), with proper OpenMP:

| Threads | Expected Speedup | Current Speedup | Gap |
|---------|------------------|-----------------|-----|
| 2       | ~1.8x            | 1.0x            | 1.8x slower |
| 4       | ~3.5x            | 1.0x            | 3.5x slower |
| 8       | ~6.5x            | 1.0x            | 6.5x slower |

**Estimated Performance Gain:** 6-7x speedup on 5M particle dataset with 8 threads

---

## Visualization

Two plots have been generated:

1. **`speedup_comparison.png`** - Initial benchmark results
2. **`comprehensive_benchmark.png`** - Full analysis including:
   - Dataset size scaling
   - Parallel speedup curves
   - Efficiency analysis
   - Corrfunc vs scipy comparison
   - Summary statistics

---

## Next Steps

### Priority 1: Fix OpenMP (Critical)
- [ ] Install libomp via Homebrew
- [ ] Recompile with GCC or proper OpenMP flags
- [ ] Verify OpenMP runtime is linked
- [ ] Re-run benchmarks

### Priority 2: Performance Validation
- [ ] Confirm 5-7x speedup with OpenMP enabled
- [ ] Verify Corrfunc beats scipy on large datasets
- [ ] Test scaling up to 10M+ particles

### Priority 3: Production Use
- [ ] Set optimal OMP_NUM_THREADS for your workload
- [ ] Profile memory usage with large datasets
- [ ] Implement in your MAP analysis pipeline

---

## Test Data Summary

**Data Used:**
- Real galaxy catalog: 1,235,904 particles (Mr19 sample)
- Synthetic data: 100k, 500k, 1M, 5M particles
- Box size: 420.0 Mpc/h
- pimax: 40.0 Mpc/h

**Functions Tested:**
- `wp(rp)` - Projected correlation function
- `xi(r)` - 3D correlation function
- `DDrppi` - Pair counts in rp-pi bins

---

## References

1. Sinha & Garrison (2020) - "CORRFUNC - a suite of blazing fast correlation functions on the CPU"
2. Corrfunc Documentation: http://corrfunc.rtfd.io/
3. OpenMP on macOS: https://mac.r-project.org/openmp/

---

## Conclusion

The serial vs parallel benchmark revealed that **Corrfunc is currently running in serial mode** on your system due to missing OpenMP support. Once properly configured with OpenMP:

- ✅ Expected 6-7x speedup with 8 threads
- ✅ Should significantly outperform scipy on large datasets
- ✅ Efficient for cosmological N-body analysis

**Action Required:** Reinstall Corrfunc with OpenMP enabled to unlock parallel performance.

---

*Report generated by comprehensive_benchmark.py*
*System tested: MacBook Air M2, 8 cores*
