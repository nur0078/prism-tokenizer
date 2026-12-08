# PRISM Tokenizer: Rigorous 1GB+ Validation Benchmark & Downstream LM Report

## Overview
This repository provides publication-grade validation results of the **PRISM Tokenizer** across standard and edge-case benchmarks, evaluating intrinsic statistics, multi-domain BPT density, C++/CUDA raw VRAM throughput, vocabulary scaling, downstream 34M Transformer training (BPB), and curricular multi-digit arithmetic.

## Key Architectural Advantages
1. **Integer Place-Value Invariance**: Retains alignment across digits regardless of prefix offsets.
2. **High GPU VRAM Throughput**: Achieves near-saturated PCIe & kernel execution speeds on high-end hardware.
3. **Case Morphism & Unseen Generalization**: Provides robust preservation under case perturbations.

## Performance Visualizations
Below are the diagnostic summary plots showing learning curves and throughput benchmarks:
- **Downstream 34.09M Parameter LM BPB Trajectory**
- **Multi-Domain Compression Density (BPT)**
- **Direct 16MB Multi-Threaded Throughput Comparison**
- **Curricular Arithmetic Exact-Match Performance**

All results generated programmatically on Google Colab hardware suites.
