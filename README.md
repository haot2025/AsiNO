# Axisymmetry-informed Neural Operators (AsiNO)

This repository contains the official implementation of **Axisymmetry-informed Neural Operators** (ICLR2027).

## Overview

AsiNO explores a complementary principle for neural operator design: learning from the physical response structure of a system, rather than relying solely on global group symmetries. Starting from an axisymmetric Green's function, AsiNO derives a structured spherical spectral convolution governed by a preferred response axis and Legendre polynomials.

**AsiNO convolution** parameterizes the spectral kernel for channel $c$ and harmonic degree $\ell$ as

$\kappa^A_\theta(c,\ell)=a_\theta(c,\ell)P_\ell(\mathbf n\cdot\mathbf d_\theta(c)).$

Here, $\mathbf d_\theta(c)$ is a learnable latent axis, $\mathbf n$ is the reference north pole, and $a_\theta(c,\ell)$ controls the spectral response strength. Sharing a latent axis across harmonic degrees provides a structured physical prior while avoiding dense channel-to-channel spectral transformations.

- **AsiNO convolution:** Axisymmetry-informed, channel-wise spectral learning derived from a physically structured Green's response.
- **AsiNO network:** Integrates the derived convolution into a standard spherical encoder–operator–decoder architecture.
- **Hierarchical AsiNO:** Extends the convolution to a multi-resolution U-shaped architecture with configurable depth.

![AsiNO theoretical framework and network architecture](assets/asino_overview.png)

*Figure 1. From an axisymmetric Green's response to the derived spectral convolution and AsiNO architecture.*

## Repository Structure

```text
AsiNO/
├── assets/
│   └── asino_overview.png        # Theoretical framework and architecture
├── models/
│   └── AsiNO/
│       ├── asino.py              # AsiNO network and operator blocks
│       └── _layers.py            # AsiNO spectral convolution
├── SWE/
│   ├── models/                   # Standard AsiNO and SWE solver
│   └── train_swe.py              # Spherical shallow water experiments
├── WB/
│   ├── models/                   # Hierarchical AsiNO
│   ├── configs/AsiNO.yaml        # Weather forecasting configuration
│   ├── global_forecast/          # Training and evaluation scripts
│   └── requirements.txt
└── README.md
```

## Experiments

### Shallow Water Equations (SWE)

The SWE experiment uses an on-the-fly spherical shallow water solver.

```bash
cd SWE
python train_swe.py
```

### Weather Forecasting (WB)

Prepare the processed WeatherBench data according to the data loader and set `data.root_dir` in `configs/AsiNO.yaml`. The network and training settings can also be configured in this file.

```bash
cd WB
python -m global_forecast.train_AsiNO --config configs/AsiNO.yaml
```

For evaluation, set the checkpoint path in `global_forecast/test_AsiNO.py` and run:

```bash
python -m global_forecast.test_AsiNO --config configs/AsiNO.yaml
```

## Datasets and Benchmarks

| Benchmark | Source |
| --- | --- |
| Spherical Shallow Water Equations | [torch-harmonics](https://github.com/NVIDIA/torch-harmonics) |
| Weather Forecasting | [WeatherBench](https://github.com/pangeo-data/WeatherBench) |

We thank the authors of these datasets and benchmark implementations for making their resources publicly available.

## Citation

Citation information will be added soon.
