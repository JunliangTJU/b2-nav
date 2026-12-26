# B2-Nav

**B²-Nav** is a brain–cerebellum collaborative framework for vision-language navigation in unknown dynamic environments.

The system separates semantic reasoning from real-time control. A vision-language model acts as the brain and performs instruction decomposition, active viewpoint selection, target grounding, and instance-memory updates. A local navigation stack builds an online map and uses Nav2/NavFn to turn selected coordinates into a collision-aware path. A reinforcement-learning cerebellum tracks that path from RGB-D, LiDAR, odometry, and local obstacle cues while braking or replanning around dynamic obstacles.

## Highlights

- Provider-neutral vision-language inference through any OpenAI-compatible Chat Completions endpoint
- Explicit brain, navigation-planning, and cerebellum interfaces with structured inputs and outputs
- Online mapping, active observation selection, target approach-point generation, and task-level instance memory
- Nav2/NavFn global planning with a PPO local path-tracking policy
- Offline protocol tests, simulator-side checks, reproducibility notes, and credential safety boundaries

## Repository status

This public repository contains the research source code, configuration files, tests, small USD assets, and technical documentation. It excludes Isaac Sim, ROS 2, third-party assets, model weights, experiment outputs, videos, private course material, and credentials.
Internal notes, request templates, machine-local paths, and historical run reports are excluded from the public tree.

The default public backend is the generic `api` backend. DeepSeek remains available as an explicit compatibility option, while the documented workflow uses provider-neutral configuration.

## Method overview

```text
natural-language instruction + selected RGB frames
                         |
             VLM brain and instance memory
       task steps, viewpoints, target boxes, approach poses
                         |
                 navigation planner
       online map -> Nav2/NavFn collision-aware path
                         |
              PPO cerebellum controller
       RGB-D + LiDAR + odometry -> velocity commands
                         |
                 JetBot in Isaac Sim
```

The public implementation targets the warehouse tasks described in `configs/demos/` and `docs/`. Full demonstrations require the simulator, ROS 2, local maps, policy checkpoints, and the selected VLM service.

## Repository layout

- `brain/` task decomposition, mission state, and brain-side contracts
- `vlm/` provider-neutral and provider-specific vision-language clients
- `perception/` RGB-D grounding, instance matching, and approach-point generation
- `navigation/` online mapping, viewpoint search, path planning, path tracking, and dynamic-obstacle handling
- `learning/` PPO environments, networks, rewards, and training entry points
- `sim/` Isaac Sim scenes, sensors, robot setup, and dynamic obstacles
- `configs/` robot, sensor, scene, navigation, task, and training configurations
- `scripts/` launchers, checks, and demos
- `tests/` offline unit tests and replay tests
- `docs/` implementation notes and reproducibility guidance

## Requirements

The complete stack needs Linux, an NVIDIA GPU, Isaac Sim 4.5, ROS 2 Humble, Nav2, and SLAM Toolbox. Local Qwen3-VL inference and PPO training require additional model and CUDA environments. Install simulator and ROS dependencies through their official distribution channels.

For the provider-neutral client and offline checks, install the Python dependencies listed in `requirements.txt`. PyTorch should be installed using the wheel that matches the local CUDA or Isaac Sim environment.

```bash
git clone https://github.com/JunliangTJU/b2-nav.git
cd b2-nav
python3 -m pip install -r requirements.txt
```

## API configuration

The documented cloud path uses an OpenAI-compatible Chat Completions endpoint. The endpoint may be OpenAI, a hosted inference provider, or a self-hosted vLLM/Ollama gateway that implements the same request schema.

```bash
export VLM_API_KEY='your-api-key'
export VLM_API_BASE_URL='https://api.openai.com/v1'
export VLM_API_MODEL='gpt-4o-mini'
```

`OPENAI_API_KEY` is accepted as a fallback for `VLM_API_KEY`. The code never writes credentials into navigation arguments or child simulator processes. Use a local shell environment or a secret manager and never commit `.env.*` files.

Run an instruction-only planning check before starting Isaac Sim.

```bash
python3 scripts/run_language_navigation.py \
  --vlm-backend api \
  --api-base-url "$VLM_API_BASE_URL" \
  --api-model "$VLM_API_MODEL" \
  --plan-only \
  --instruction '先到空木托盘旁停下，再到蓝色运输小车旁停下'
```

For a simulator run, use the same backend options together with the required Isaac Sim, ROS 2, scene, map, and PPO policy setup.

```bash
python3 scripts/run_language_navigation.py \
  --vlm-backend api \
  --api-base-url "$VLM_API_BASE_URL" \
  --api-model "$VLM_API_MODEL" \
  --instruction '去蓝色运输小车旁边停下' \
  --controller ppo \
  --headless
```

DeepSeek can be selected explicitly with `--vlm-backend deepseek` and `DEEPSEEK_API_KEY`. The local Qwen path uses `--vlm-backend qwen` and requires local model weights.

## Reproducibility

Run the static and offline checks first.

```bash
python3 -m compileall -q brain configs learning navigation perception scripts sim tests vlm
python3 -m unittest discover -s tests
```

Use the configuration files under `configs/` to record the scene, sensor setup, map resolution, PPO checkpoint, reward configuration, and task instruction. Each experiment should use a new output tag. The simulator logs, RGB-D frames, maps, videos, and checkpoints are intentionally outside the public source release. See `docs/REPRODUCIBILITY.md` for the artifact checklist and the boundary between source code and locally generated evidence.

## Limitations

The current public implementation supports task-local instance memory and online navigation in the released warehouse scenes. It does not claim cross-task lifelong semantic memory or broad real-world generalization. Cloud inference sends the selected prompt and image frames to the configured provider and may incur cost or be subject to that provider's privacy policy.

## License and citation

The source code is released under the [MIT License](LICENSE). Isaac Sim, ROS 2, Nav2, third-party assets, model weights, and external data remain under their respective licenses.

If B2-Nav supports your research, please cite the metadata in [`CITATION.cff`](CITATION.cff).
