# Warp on AMD GPUs (HIP/ROCm)

NVIDIA Warp 1.20.1 built for AMD GPUs through HIP/ROCm. Kernels, graph capture
and the bundled examples run on the GPU, which Warp lists as `cuda:0`.

## Requirements

| Component | Version |
|---|---|
| GPU | AMD Radeon 8060S (`gfx1151`) |
| OS | Ubuntu 24.04 with the in-tree `amdgpu` kernel driver |
| ROCm | 7.14.1 at `/opt/rocm` |
| Python | 3.12 |
| Compiler | GCC 13 |
| Tools | `git`, `git-lfs` |

Check the GPU and the ROCm version:

```bash
rocminfo | grep -E 'Name:|gfx'
cat /opt/rocm/.info/version
```

## Install

```bash
# 1. Clone. git-lfs must be set up first: the example assets are LFS objects.
git lfs install
git clone -b amd-integration-halo https://github.com/AMD-Ecosystem/warp
cd warp

# 2. Create a Python environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy setuptools packaging wheel

# 3. Put the ROCm runtime libraries on the library path
export LD_LIBRARY_PATH="$(dirname "$(find -L /opt/rocm -maxdepth 3 -name 'libamdhip64.so.7' | head -1)")":$LD_LIBRARY_PATH

# 4. Build Warp for the GPU
./build_amd.sh

# 5. Install Warp into the environment
pip install -e .
```

`build_amd.sh` builds for `gfx1151` against `/opt/rocm`. Set `HIP_ARCH` or
`ROCM_PATH` to change either. The first build downloads the Clang toolchain
that Warp uses for CPU kernels.

Repeat step 3 in every new shell before using Warp.

## Check the installation

```bash
python tools/run_gfx1151_smoke.py
```

The last line of the output is `✅ GFX1151 smoke test PASSED`.

```bash
python -c "import warp as wp; wp.init(); print(wp.__version__, wp.get_device('cuda:0').name)"
```

The last line is `1.20.1 AMD Radeon 8060S Graphics`.

## Run the examples

The mesh examples load USD assets, so install `usd-core` first:

```bash
pip install usd-core
```

Each of these runs on the GPU and exits without an error:

```bash
# Graph capture: a simulation step recorded once and replayed
python -m warp.examples.core.example_graph_capture --device cuda:0 --headless --num-frames 200

# Particles with a hash grid (discrete element method)
python -m warp.examples.core.example_dem --device cuda:0 --stage-path None --num-frames 100

# Smoothed-particle hydrodynamics
python -m warp.examples.core.example_sph --device cuda:0 --stage-path None --num-frames 50

# Mesh-mesh intersection with BVH queries
python -m warp.examples.core.example_mesh_intersect --device cuda:0 --stage-path None

# Ray casting against a mesh
python -m warp.examples.core.example_raycast --device cuda:0 --headless
```

A minimal kernel of your own:

```python
import warp as wp

@wp.kernel
def scale(x: wp.array(dtype=float), s: float):
    i = wp.tid()
    x[i] = x[i] * s

x = wp.ones(8, dtype=float, device="cuda:0")
wp.launch(scale, dim=8, inputs=[x, 3.0], device="cuda:0")
print(x.numpy())  # [3. 3. 3. 3. 3. 3. 3. 3.]
```

## Newton

[Newton](https://github.com/newton-physics/newton) is a physics engine built on
Warp. Install it into the same environment:

```bash
pip install "newton[sim,importers,examples]==1.9.0"
```

Newton then uses the Warp built above. Check it:

```bash
python -c "import warp, newton; print(warp.__file__, newton.__version__)"
```

The path printed is inside this checkout.

Robot examples with the MuJoCo solver:

```bash
python -m newton.examples robot_anymal_c_walk --viewer null --num-frames 300
python -m newton.examples robot_cartpole --viewer null --num-frames 300
python -m newton.examples robot_h1 --viewer null --num-frames 300
python -m newton.examples robot_g1 --viewer null --num-frames 300
python -m newton.examples robot_allegro_hand --viewer null --num-frames 300
```

Rigid bodies and shapes:

```bash
python -m newton.examples basic_pendulum --viewer null --num-frames 300
python -m newton.examples basic_shapes --viewer null --num-frames 300
```

Cloth, cables and soft bodies:

```bash
python -m newton.examples cloth_hanging --viewer null --num-frames 300
python -m newton.examples cloth_bending --viewer null --num-frames 300
python -m newton.examples cable_twist --viewer null --num-frames 300
python -m newton.examples softbody_hanging --viewer null --num-frames 300
```

Drop `--viewer null` to open the interactive viewer.

## PyTorch

PyTorch is optional; only Warp's `torch` interop needs it. Install the build for
`gfx1151`:

```bash
pip install torch --index-url https://rocm.nightlies.amd.com/v2/gfx1151/
```

In a process that uses both, import `torch` before `warp`.

## More information

- [REFERENCE-AMD.md](REFERENCE-AMD.md): supported hardware, ROCm versions and
  the container route, tested configuration, build options, optional settings,
  troubleshooting.
- [KNOWN_ISSUES-AMD.md](KNOWN_ISSUES-AMD.md): known issues of this build.
- [Warp documentation](https://nvidia.github.io/warp/stable/).

## License

Apache-2.0. See `LICENSE.md`.
