This holds some of the GC experiments that use 1-bit remembered sets.

To build them, use `make c`, `make cl`, `make vk` (or `make hip` for legacy HIP).

C has all the algorithms (AVX2 + runtime-dispatched AVX-512/GFNI); the GPU versions do not have parity. Override matrix size with `make -B c CFLAGS="-O3 -march=native -DNUM_BITS=512"`.

For `make vk`, clone and build [tart](https://codeberg.org/softcookiepp/tart) first:

```sh
git clone --depth 1 --recurse-submodules --shallow-submodules https://codeberg.org/softcookiepp/tart
cmake -S tart -B tart-build -DCMAKE_BUILD_TYPE=Release
cmake --build tart-build -j
```
