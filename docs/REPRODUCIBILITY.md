# Reproducibility checklist

B2-Nav separates source code from simulator outputs and external model services. This page records the minimum information required to reproduce an experiment without publishing credentials or vendor-restricted artifacts.

## Record for every run

- Git commit and repository version
- Isaac Sim, ROS 2, Nav2, SLAM Toolbox, Python, CUDA, and PyTorch versions
- Scene configuration, map configuration, sensor configuration, and robot asset revision
- Natural-language instruction and task order
- VLM backend name, endpoint family, model identifier, request timeout, and token limits
- PPO checkpoint, policy configuration, reward configuration, and random seeds
- Controller mode, active-search setting, dynamic-obstacle setting, and output tag
- Success definition, goal standoff threshold, collision threshold, trajectory metric, and inference-time measurement rule

Never record API keys, bearer tokens, raw authorization headers, or private image data in an experiment report.

## Source-side checks

```bash
python3 -m compileall -q brain configs learning navigation perception scripts sim tests vlm
python3 -m unittest discover -s tests
```

The first command is independent of Isaac Sim. The unit tests cover provider protocol handling, planning contracts, map and path utilities, and offline replay logic. Full simulator tests require the environments listed in the root README.

## Artifact policy

The public repository contains configuration and code needed to understand the method. The following remain local or should be released separately after license and privacy review:

- Isaac Sim and ROS 2 installations
- Model checkpoints and third-party robot or warehouse assets
- RGB-D frames, videos, maps, control logs, and large generated reports
- API credentials and provider responses containing sensitive data

For a publishable benchmark release, package the exact configuration files, checkpoint checksums, seed list, metric scripts, and a redacted manifest. A public result should be accompanied by the commit hash that generated it.
