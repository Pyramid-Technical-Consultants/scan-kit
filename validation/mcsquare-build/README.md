# Scalar-collapse MCsquare build

`mc-validate` goldens are Monte Carlo reference dose distributions produced by
MCsquare, the code scan-kit's GPU engine ports. Two properties of upstream
MCsquare shape everything in this directory:

- Its computational core is written in the Intel Cilk array-section dialect
  (`arr[0:VLENGTH]` throughout) and links Intel MKL's VSL random-number
  generators. No current compiler builds it: Cilk array sections were removed
  even from Intel's own compilers, and upstream never ported away from them
  (the submodule here is upstream's master).
- The prebuilt binaries upstream ships — which is how the original goldens in
  `validation/goldens/` were produced, no compiler was ever needed — have the
  250 MeV nuclear-data ceiling compiled in. Validating the extended-energy
  tables (`docs/software/nuclear-data-extension.md`) requires a patched build.

`build.py` produces that build with clang alone. See the docstring for the
three transformations (scalar collapse, dependency shims, 330 MeV patches) and
why each is sound.

## Usage

```
python validation/mcsquare-build/build.py path/to/build-dir
```

Then point the validation harness at the result and regenerate goldens:

```
set MCSQUARE_DIR=path\to\build-dir\MCsquare_win.exe     :: Windows
export MCSQUARE_DIR=path/to/build-dir/MCsquare          :: Linux/macOS

cargo run -p scan-kit-compute --bin mc-validate -- full --write-goldens
```

Golden generation reads the extended materials tree
(`third_party/mcsquare-extended/Materials`, regenerated with
`cargo run -p scan-kit-io --bin extend-mc-nuclear` when missing); below 250 MeV
that tree is byte-identical to stock MCsquare data, so low-energy goldens are
unaffected in expectation.

The scalar build has no SIMD. Budget roughly 5–15 minutes per 1e7-primary
water golden depending on energy (deeper penetration costs more), less with
many cores since OpenMP threading still applies. Cases generate sequentially;
run independent cases in parallel shells if in a hurry.

## Validating the build itself

The RNG shim means this build is not bit-identical to the prebuilt binaries,
so before trusting any golden from a fresh build, reproduce a low-energy
golden and compare against the committed ones (which came from the prebuilt
binaries):

```
cargo run -p scan-kit-compute --bin mc-validate -- fast --case water_100_s1_narrow --write-goldens --golden-primaries 2000000
```

— into a scratch golden dir (`MC_VALIDATE_GOLDEN_DIR`), then compare IDD
profiles against `validation/goldens/water_100_s1_narrow.npz`. The reference
numbers for the build these files came from, against the original
prebuilt-binary golden: IDD within 0.18% at the peak, plateau ratio 1.0015,
identical r80/r90, lateral sigmas within 0.4%. Anything in that neighborhood
validates the build; systematic deviation means something in the toolchain
changed and the goldens must not be trusted.
