# tdc

*typed, dimensional compression for vectors, rasters, frame stacks and volumes*

<!-- badges: start -->
[![CI](https://github.com/gcol33/tdc/actions/workflows/ci.yml/badge.svg)](https://github.com/gcol33/tdc/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!-- badges: end -->

tdc compresses typed numeric arrays, such as a column of timestamps, a satellite tile, a stack of image frames or a voxel grid, into self-describing block records that decode back byte for byte.

The library is written in C11 and was extracted from the compression backend of [vectra](https://github.com/gcol33/vectra), an R package for columnar tables on disk. The unit of work is a block: a pointer to the data, its element type, its shape and a semantic layout that says how the data is to be traversed (`VECTOR_1D`, `RASTER_2D`, `STACK_2D` or `VOLUME_3D`). A frame stack and a voxel grid are both rank 3 in memory and differ only in the neighbourhood a predictor may consult, so the layout is chosen by the caller and never inferred. A codec spec names one model, up to four transforms and up to four entropy coders, and a block runs through them in order: the model predicts each element from its neighbours and emits residuals, the transforms rewrite the residuals into bytes that compress well, and the entropy coder compresses those bytes. The output is one block record whose header carries every field needed to decode it. You pick the model that matches the structure of your data, and the ratio follows from that choice.

tdc supports:

- **Four layouts through one pipeline.** The same encode and decode calls take a 1D vector, a 2D raster, a stack of 2D slices or a 3D volume; the model dispatcher branches on the layout.
- **Models for each layout.** First differences and floating-point predictors for vectors, dictionaries for strings and repeated values, a sparse-zero model, left, up, average and Paeth predictors for rasters, per-tile plane fits, a fused quantise-then-predict model, inter-slice prediction for stacks and 3D neighbourhood predictors for volumes.
- **Transforms and entropy coders.** Zigzag, byte shuffle, bit shuffle and quantisation as a chain, followed by a native LZ77 coder in several variants, canonical Huffman, finite state entropy, per-lane coding and, when linked against zlib, deflate.
- **Caller-owned memory.** Every allocation inside the library goes through a `realloc_fn` the caller installs on the output buffer, so an arena or a tracked allocator sees every byte. The library keeps no global state, and two threads can encode or decode different blocks at the same time.
- **A versioned on-disk format.** Writers emit the current generation of container and block record, and readers accept every earlier generation.

The test suite in `tests/` runs a round trip for every model, transform and entropy coder, along with adversarial inputs, corrupted entropy payloads and format validation, and the CI workflow builds the library and runs that suite with and without zlib. Every code example in the documentation is a program under `docs/examples/` that is compiled with the library's own warning flags, and the byte counts quoted in the documentation come from running those programs.

## Installation

tdc builds with CMake 3.15 or later and a C11 compiler. The CMake build adds `/W4 /permissive-` under MSVC and `-Wall -Wextra -Wpedantic -Wshadow` under gcc and clang, enables AVX2 by default (`TDC_ENABLE_AVX2`), and links `libm` on every platform except Windows. The deflate backend is optional and needs zlib (`TDC_HAVE_ZLIB`); every other backend builds without a dependency.

Add the tree to a CMake project with `add_subdirectory()` and link the `tdc` target. The target carries its public include directory, so `#include "tdc.h"` resolves in the consumer:

```cmake
cmake_minimum_required(VERSION 3.15)
project(my_app C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(TDC_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(TDC_BUILD_BENCH    OFF CACHE BOOL "" FORCE)
set(TDC_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(TDC_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/tdc)

add_executable(my_app src/main.c)
target_link_libraries(my_app PRIVATE tdc)
```

A build system other than CMake compiles `src/*/*.c` directly with `include/` on the include path; on Linux it also needs `-D_POSIX_C_SOURCE=200809L` and `-lm`. [Integration](https://gcol33.github.io/tdc/integration/) gives the Makefile and R Makevars versions, the allocator contract and the threading rules. The library is at version 0.x: the public headers under `include/tdc/` are frozen within a minor version, and a break between minor versions is listed in [CHANGELOG.md](CHANGELOG.md).

To build the library on its own with its tests:

```sh
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Usage

1. Describe the data as a `tdc_block`: the pointer, the element type, the layout and the shape, with `tdc_shape_set_contiguous()` filling the strides.
2. Choose a `tdc_codec_spec`: a model, and optionally transforms and entropy coders.
3. Encode with `tdc_encode_block()` into a `tdc_buffer` that carries the allocator.
4. Decode with `tdc_decode_peek()` to size the destination, then `tdc_decode_block_into()`.

```c
#include "tdc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *my_realloc(void *user, void *ptr, size_t n) {
    (void)user;
    if (n == 0) { free(ptr); return NULL; }
    return realloc(ptr, n);
}

int main(void) {
    int64_t values[256];
    for (int i = 0; i < 256; ++i) values[i] = 1000 + (int64_t)i * 3;

    tdc_block src = {0};
    src.data = values;
    src.dtype = TDC_DT_I64;
    src.layout = TDC_LAYOUT_VECTOR_1D;
    src.shape.rank = 1;
    src.shape.dim[0] = 256;
    tdc_shape_set_contiguous(&src.shape);

    tdc_codec_spec spec = {0};
    spec.model = TDC_MODEL_DELTA_1D;
    spec.entropy[0] = TDC_ENTROPY_LZ;

    tdc_buffer enc = {0};
    enc.realloc_fn = my_realloc;
    tdc_status st = tdc_encode_block(&src, &spec, &enc);
    if (st != TDC_OK) { puts(tdc_strerror(st)); return 1; }
    printf("input %zu bytes, encoded %zu bytes\n", sizeof values, enc.size);

    tdc_block dst = {0};
    size_t need = 0;
    tdc_decode_peek(enc.data, enc.size, &dst, &need);
    dst.data = my_realloc(NULL, NULL, need);
    st = tdc_decode_block_into(enc.data, enc.size, &dst);
    if (st != TDC_OK) { puts(tdc_strerror(st)); return 1; }
    printf("decoded matches: %s\n", memcmp(dst.data, values, need) == 0 ? "yes" : "no");

    my_realloc(NULL, dst.data, 0);
    my_realloc(NULL, enc.data, 0);
    return 0;
}
```

```
input 2048 bytes, encoded 107 bytes
decoded matches: yes
```

The caller keeps ownership of `values`: the pointer stays valid for the call and the library never frees it. The allocator convention has three cases: `(user, NULL, n)` allocates, `(user, p, 0)` frees and `(user, p, n)` grows. Every entry point returns a `tdc_status`, which `tdc_strerror()` turns into a one-line message; on failure the output buffer is unchanged and nothing is left to clean up beyond the caller's own allocations. The element types are signed and unsigned integers of 8 to 64 bits, 16, 32 and 64-bit floats, and variable-width strings, which use the `offsets` field of the block and decode through `tdc_decode_block_varlen()`.

## Choosing a model

The ratio comes from the model. [Quickstart](https://gcol33.github.io/tdc/quickstart/) encodes one 4,096-element `i32` ramp with three specs: `RAW` gives 16,464 bytes for 16,384 bytes of input, the 80-byte block header included, and `DELTA_1D` followed by `LZ` gives 111 bytes, since the residuals are a near-constant stream the entropy coder collapses. A model that does not match the layout is refused before anything is written, with `TDC_E_LAYOUT`. [Models](https://gcol33.github.io/tdc/backends/models/), [Transforms](https://gcol33.github.io/tdc/backends/transforms/) and [Entropy](https://gcol33.github.io/tdc/backends/entropy/) give one worked example per backend, with the accepted types and layouts, benchmarks on real inputs and the cases where the backend is the wrong choice.

## The block record on disk

Each encoded block is a record with an 80-byte header that names the element type, the layout, the shape, the codec stages and the size of every section, followed by the model's side metadata and the payload. Container metadata is duplicated into the record on purpose, so a block copied out of one container still decodes. The format is little-endian on disk and at runtime, and the on-disk generation is versioned: the current writer emits `TDCF` containers and `TDBK` block records, and the reader keeps accepting the earlier `TDC1` and `BLKB` generations. [On-disk format](https://gcol33.github.io/tdc/format/on-disk/) annotates every field against a hex dump.

## Extending the registry

Backends are dispatched by a 16-bit id, with ranges reserved for core, experimental and user-defined ids. `tdc_model_register()` and its transform and entropy counterparts in `tdc/plugin.h` accept a backend with an id in the user range before any encode or decode starts. [Custom backends](https://gcol33.github.io/tdc/extending/custom-backends/) walks through adding one.

## Documentation

Start with [Quickstart](https://gcol33.github.io/tdc/quickstart/): from a raw buffer to a block, one round trip, then one example per layout.

- [Integration](https://gcol33.github.io/tdc/integration/): CMake subproject, vendored sources, the allocator contract, threading and the version policy.
- [Models](https://gcol33.github.io/tdc/backends/models/), [Transforms](https://gcol33.github.io/tdc/backends/transforms/), [Entropy](https://gcol33.github.io/tdc/backends/entropy/): one walkthrough per backend with benchmarks and edge cases.
- [On-disk format](https://gcol33.github.io/tdc/format/on-disk/): the container header and block record, field by field.
- [Predictor math](https://gcol33.github.io/tdc/theory/predictors/) and [LZ inner loop](https://gcol33.github.io/tdc/theory/lz-inner-loop/): why the predictors and the matcher are written the way they are.
- [Tuning](https://gcol33.github.io/tdc/performance/tuning/): which knob moves which number.
- [Custom backends](https://gcol33.github.io/tdc/extending/custom-backends/): adding a model, transform or entropy coder.
- [Troubleshooting](https://gcol33.github.io/tdc/reference/troubleshooting/): every status code with a likely cause and a fix.
- [Migration from vectra](https://gcol33.github.io/tdc/reference/migration-vtr/): coming from the `.vtr` format.
- The public headers under `include/tdc/` document every type and function; `tdc.h` includes them all.

## Getting help

Questions and bug reports go to the [GitHub issues](https://github.com/gcol33/tdc/issues). A bug report is easiest to act on with the block's type, layout and shape, the codec spec and the status code returned.

## Support

> "Software is like sex: it's better when it's free." — Linus Torvalds

I'm a PhD student who builds tools in my free time because I believe good tools should be free and open. I started these projects for my own work and figured others might find them useful too.

If this package saved you some time, buying me a coffee is a nice way to say thanks. It helps with my coffee addiction.

[![Buy Me A Coffee](https://img.shields.io/badge/-Buy%20me%20a%20coffee-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/gcol33)

## License

tdc is licensed under MIT. See [LICENSE](LICENSE).
