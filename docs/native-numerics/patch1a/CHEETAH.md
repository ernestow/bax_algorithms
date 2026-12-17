# Cheetah: optional simulation dependency

Cheetah is a PyTorch-based accelerator simulation framework. The existing BAX solenoid alignment example uses it to simulate particle beams, solenoids and drift spaces without live beam time. It predates Patch 1A.

Origin: original BAX source at 60892fac149177529457093b5bb77fc984f7d421, examples/solenoid_alignment.ipynb, first code cell. The original pyproject.toml declares neither a core nor an optional Cheetah dependency. Treat it as an optional example/qualification dependency, not a production requirement.

The notebook imports ParticleBeam from cheetah.particles and Solenoid, Drift, Segment from cheetah.accelerator. The package distribution name is cheetah-accelerator; the import name is cheetah.

Qualification incident: 5 focused tests and 17 full regression tests passed (including CPU/CUDA precision tests). Notebook execution then stopped with ModuleNotFoundError: No module named 'cheetah'. Installing cheetah-accelerator==0.8.5 in xopt-numerics-dev with --no-deps resolved the import failure; CUDA remained available. All three local notebooks subsequently completed. Those historical runs preceded the explicit Cheetah FP64 checks in Patch 1A.1. The corrected simulation qualification is pending execution.

![Simulation versus production architecture](cheetah-architecture.png)

## Notebook preflight

Run before full notebook qualification; preserve existing numerical package pins.

```bash
conda activate xopt-numerics-dev
python -m pip install --no-deps cheetah-accelerator==0.8.5
python -m pip check
python -c 'from cheetah.particles import ParticleBeam; from cheetah.accelerator import Solenoid, Drift, Segment'
```

Do not reapply Patch 1A to resume notebooks. Keep bax-reference-a unchanged. This addendum does not change runtime packaging or claim full simulation FP64 qualification.

Patch 1A.1 explicitly constructs FP64 beam, solenoid, drift and scan tensors; checks registered lattice floating state, input/output particle data and energy, and x/y tracking output. The full original optimization loops are retained. The optional dependency is not added to BAX runtime requirements.
