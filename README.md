# surprise-mimic

Train humanoid and wheel-legged robot control policies on Apple Silicon using Burn and CubeCL Metal differentiable physics. [Project site](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](README.md.zh) · [NablaMimic paper](https://arxiv.org/abs/2610.41654)

## Workspace

| Crate | Responsibility |
| --- | --- |
| [`surprise-tasks`](crates/surprise-tasks) | All concrete RL tasks (`velocity/` locomotion/stairs/jump/stand-up/RMA + `tracking/` whole-body motion tracking, one task per file), task registry, and task workflows |
| [`surprise-rl`](crates/surprise-rl) | NablaPO Burn actor/critic networks (`MimicDualStream`, `FeedForward`, `Recurrent`), action-target regression, Burnpack checkpoints, and generic `OnPolicyRunner` / `BpttRolloutCollector` |
| [`surprise-lab`](crates/surprise-lab) | Unified manager-based RL environment (`ManagerBasedRlEnv`), 9 peer runtime managers, `TermRegistry`, built-in `mdp::*` terms, runtime assembly, and procedural terrain |
| [`surprise-engine`](crates/surprise-engine) | Multi-robot differentiable CubeCL Metal physics solver (`ForestEngine`), kinematic/sparse-Cholesky layout & static feature gates, generic kinematics, and scene ray queries |
| [`surprise-model`](crates/surprise-model) | Canonical `EngineModel`, MuJoCo MJCF/URDF importer, capability checks, ONNX loader, and TOML robot profiles |
| [`surprise-kernel`](crates/surprise-kernel) | Custom GPU/CPU kernels organized as one top-level module per kernel family (`random`, `activation`, `clip`, `ops`, `history`, `quat`, `gather`) |

Run `cargo x tasks` to list registered tasks and `cargo test --locked --workspace` for the workspace tests. The Rust source is available under Apache-2.0. [License](LICENSE) · [Third-party notices](NOTICE)

## Sources

- NablaMimic describes training a humanoid policy by differentiating through the simulator. [Paper](https://arxiv.org/abs/2610.41654) · [Upstream code](https://github.com/sailab-ai/NablaMimic)
- NablaPO uses simulator gradients to compute action targets for policy regression. [Paper](https://arxiv.org/abs/2611.39503) · [Upstream code](https://github.com/sailab-ai/NablaPO)
- NablaEngine provides the dynamics and adjoint algorithms adapted here. [Upstream code](https://github.com/sailab-ai/NablaEngine)
- GMR (General Motion Retargeting) retargets raw human mocap onto humanoid skeletons. [Upstream code](https://github.com/YanjieZe/GMR)
- Burn provides tensors and autodiff. CubeCL compiles and runs the Rust GPU kernels. [Burn](https://github.com/tracel-ai/burn) · [CubeCL](https://github.com/tracel-ai/cubecl)

## Cite

`surprise-mimic` is the Rust port. Cite the upstream work for the motion-tracking method, policy optimizer, and differentiable simulator.

- NablaMimic describes the motion-tracking method. [Paper](https://arxiv.org/abs/2610.41654) · [Upstream citation](https://github.com/sailab-ai/NablaMimic#-citation)
- NablaPO describes the policy optimizer. [Paper](https://arxiv.org/abs/2611.39503) · [Upstream citation](https://github.com/sailab-ai/NablaPO#-citation)
- NablaEngine provides the differentiable physics engine. [Upstream software citation](https://github.com/sailab-ai/NablaEngine#citation)

```bibtex
@article{lu2026nablamimic,
  title   = {$\nabla$Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation},
  author  = {Lu, Weyl and Chen, Yubei},
  journal = {arXiv preprint arXiv:2610.41654},
  year    = {2026}
}

@article{lu2026nablapo,
  title   = {$\nabla$PO: Ultra-Efficient Policy Optimization Through Environment Gradients},
  author  = {Lu, Weyl and Zhu, Gao and Lai, Weijie and Xia, Zaishuo and Chen, Yubei},
  journal = {arXiv preprint arXiv:2611.39503},
  year    = {2026}
}

@software{nablaengine,
  title  = {NablaEngine: fast and exact differentiable physics simulation for embodied AI},
  author = {Lu, Weyl and Zhu, Gao and Yao, Shaoxiong and Chen, Yubei and {The NablaEngine contributors}},
  year   = {2026},
  url    = {https://github.com/sailab-ai/NablaEngine}
}
```
