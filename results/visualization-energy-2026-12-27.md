# Visualization timestep and energy conservation

## Experiment

The original visualization showed rapid dispersion between steps 10 and 15.
To investigate numerical integration error, three runs used the same 1024
initial particles from `make_particles`, zero initial velocities, the refined
float4 GPU force calculation, 512 threads per block, and semi-implicit Euler.
All runs covered physical time 0 to 0.4 with snapshots every 0.05. The fixed
x-y viewport extends from -2 to +2 along both axes.

Energy is evaluated on the CPU in double precision using the actual GPU particle
states. For unit masses, G = 1, and force softening `s = 0.0001`, the diagnostic is

- Kinetic energy: `K = 0.5 * sum_i |v_i|^2`.
- Potential energy: `U = -sum_{i<j} 1 / sqrt(|r_i-r_j|^2 + s)`.
- Total energy: `E = K + U`.
- Signed relative energy change: `(E - E_initial) / abs(E_initial)`.

Each pair contributes once to potential energy. All initial runs have
`K = 0`, `U = E = -416656.885471348`. The reported energy values are in the
simulation's normalized units. The diagnostic samples the saved frames, so
intermediate energy excursions may be larger.

## Results

Signed energy change from the initial state, as a percentage:

| Physical time | dt = 0.01 | dt = 0.001 | dt = 0.0001 |
|---:|---:|---:|---:|
| 0.00 | 0.00% | 0.00% | 0.00% |
| 0.05 | +50.41% | +1.18% | -0.17% |
| 0.10 | +102.32% | +22.87% | +0.44% |
| 0.15 | +94.08% | +33.30% | +0.26% |
| 0.20 | +92.91% | +38.30% | +0.12% |
| 0.25 | +92.66% | +44.72% | +0.27% |
| 0.30 | +92.97% | +49.30% | +0.20% |
| 0.35 | +93.60% | +53.04% | +0.16% |
| 0.40 | +95.99% | +57.33% | -0.000395% |

Final energy components and particle counts within the viewport at time 0.4:

| Timestep | Steps | Kinetic | Potential | Total | Visible particles |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 40 | 153958.49 | -170675.55 | -16717.07 | 539 |
| 0.001 | 400 | 437570.06 | -615353.24 | -177783.19 | 724 |
| 0.0001 | 4000 | 641063.08 | -1057721.61 | -416658.53 | 751 |

![Matched-time simulation frames for the three timesteps](visualization-timestep-comparison.png)

At time 0.10 (step 10 of the original run), the total energy even becomes
positive, at +9663.02. During collapse the coarse integration step injects
substantial artificial energy, consistent with the subsequent dispersion.
The `0.001` timestep reduces the error but still accumulates a 57.33% energy
gain by time 0.4. With `0.0001`, the largest absolute energy drift among the
saved frames is approximately 0.44%, and a dense core persists through the
final frame. Some particles move outside the viewport even at the finest
timestep, which is compatible with gravitational scattering. The projected
particle counts alone cannot determine which individual particles are unbound.

The visualization default is therefore `0.0001` for this initial configuration,
with 4000 steps. The experiment sampled frames every 500 steps. The animation
default now samples every 4 steps, producing 1001 frames at 60 FPS over the same
physical duration. This timestep provides substantially better energy
conservation over the tested duration. Different particle counts,
initial conditions and longer trajectories may require further timestep
refinement. The benchmark kernels retain their existing `0.01` timestep.

## Reproduction

Run from the repository root with a Release build and empty output directories:

```powershell
.\build\cmake-release\nbody.exe --visualize 1024 40 5 512 results/generated/nbody-dt-0p01 2 0.01
.\build\cmake-release\nbody.exe --visualize 1024 400 50 512 results/generated/nbody-dt-0p001 2 0.001
.\build\cmake-release\nbody.exe --visualize 1024 4000 500 512 results/generated/nbody-dt-0p0001 2 0.0001
```

Each run produces nine BMP snapshots and `energy.csv`, which includes the
physical time, kinetic and potential energies, total energy, signed and
relative energy change, and the visible particle count. Generated outputs
are ignored by Git.

The Release build and both CTest tests passed, as did the refined float4
validation at 256 particles, five steps and 256 threads per block. A one-particle
visualization also retained zero kinetic and potential energy throughout.
