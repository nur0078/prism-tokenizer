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

## Running and publishing from Colab

- [Full recorded benchmark notebook](notebooks/prism_1gb_rigorous_benchmark.ipynb): public GitHub clone, no GitHub token required. Hugging Face authentication for dataset access is unchanged. Run the benchmark on a CUDA runtime; download the JSON and ZIP of named figures/results when finished.
- The earlier notebook generator (`python notebooks/build_colab_notebook.py`) produces the separate, lightweight `notebooks/prism_1gb_generated_benchmark.ipynb`. It does not overwrite the full recorded notebook or its historical outputs.
- Review the downloaded artifacts, then upload only the intended results and figures to a new GitHub branch and open a normal pull request against `main`. Neither notebook writes to GitHub, rewrites the README, nor commits/pushes automatically. Keep previous benchmark results.

If reusing an older Colab checkout, the setup cell resets this repository's origin to its public URL. Use a fresh runtime instead of discarding uncommitted or local-only changes.
