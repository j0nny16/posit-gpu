# posit-gpu

Matrix products of posits on a graphics card, with OpenCL. Every entry is the exact sum of its products, rounded once, as with a
quire: the results have the same bits as those of the posit library on the processor
([fastposit](https://github.com/j0nny16/fastposit)). There is no approximation.

- `posit<8,0>` to `posit<8,4>`, `posit<16,1>` to `posit<16,4>`, `posit<32,2>`, zero and NaR included
- Cards of NVIDIA and AMD and the graphics units of Intel's processors. The OpenCL library is loaded at run time, so a program also
  starts on computers without one
- A test program that compares every result with the library, then measures the card and the processor. It also computes many
  trajectories of the Lorenz system at once, where every single operation is rounded

Most of the code was written by Claude (Anthropic), supervised by j0nny16.

## How fast is it?

An RTX 4070 Ti against an i5-13600KF with 20 threads and AVX2. Rates are 10⁹ products of two posits per second, copying to the card and
back included:

| Type | N | Card | 20 threads | Card / threads |
|---|---:|---:|---:|---:|
| `posit<8,0>` | 2048 | 8676 | 1044 | 8.3 |
| `posit<8,1>` | 2048 | 4044 | 868 | 4.7 |
| `posit<8,2>` | 2048 | 3623 | 933 | 3.9 |
| `posit<16,1>` | 2048 | 2287 | 272 | 8.4 |
| `posit<16,2>` | 2048 | 1810 | 272 | 6.6 |
| `posit<32,2>` | 2048 | 980 | 245 | 4.0 |

Small products do not pay: one takes at least about 0.07 ms with the copies. The Iris Xe inside an i7-13700H is about as fast as the
20 threads of that processor. Nobody has tried a card of AMD yet.

## Build and test

You need CMake, a compiler for C++20 and an OpenCL driver: `opencl-nvidia` (Arch) or the driver of NVIDIA, `rocm-opencl-icd` (Ubuntu),
`rocm-opencl` (Fedora) or `rocm-opencl-runtime` (Arch) for AMD, `intel-opencl-icd` for Intel. `clinfo -l` must show the card. With AMD
the user has to be in the groups `render` and `video`.

```bash
git clone --recursive https://github.com/j0nny16/posit-gpu.git
```

```bash
cd posit-gpu && cmake -P build.cmake
```

```bash
build/posit-gpu-test
```

This takes about five minutes, `--quick` less than one, and `--help` shows all options. At the end it must say *All results have the bits
of the library*. Windows works the same way, with g++ from winlibs.com; it has been compiled there, but not run.

## Use it in a program

```cpp
#include "common/cl.hpp"
#include "matmul.hpp"
#include "probe.hpp"
```

`matmul.hpp` holds `posit_cl::Matmul<nbits, es>`, `probe.hpp` finds out what a device can do, `settings.hpp` holds the settings. `format.hpp`
and `checks.hpp` show how they fit together; for a larger example see `device/layers.hpp` in
[posit-float-network-comparisons](https://github.com/j0nny16/posit-float-network-comparisons), which computes the layers of neural
networks. The file `kernels.hpp` is generated from `kernels/` by CMake.

| File | What it is for |
|---|---|
| `kernels/` | the OpenCL code, with an explanation of the methods |
| `matmul.hpp`, `lorenz.hpp` | run the kernels |
| `probe.hpp`, `tune.hpp` | find what the device can do, and the fastest sizes of groups and tiles |
| `checks.hpp`, `measure.hpp`, `main.cpp` | the test program |
| `common/` | a small wrapper around OpenCL |
| `include/CL/` | the headers of OpenCL by Khronos (Apache 2.0) |

## License

MIT, see [LICENSE](LICENSE). The headers of OpenCL in `include/CL/` are under the Apache License 2.0.
