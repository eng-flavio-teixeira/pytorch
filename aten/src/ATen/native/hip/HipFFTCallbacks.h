#pragma once

// Host side of the hipFFT JIT callback path. The callbacks themselves are
// device code in hipfft/Callbacks.hip, compiled to a SPIR-V module that hipFFT
// links into its kernels; see cmake/HipFFTCallbacks.cmake.
//
// This file is hand-written for ROCm and is not produced by hipify: everything
// under */hip/* is in the ignore list of tools/amd_build/build_amd.py.

#include <hipfft/hipfft.h>

#include <cstdint>

namespace at::native::detail {

// Which callback a plan is built with. hipFFT compiles the callback into the
// plan's kernels, so two plans that differ only by this are different plans.
enum class HipFFTCallbackKind : int8_t {
  None,
  LoadGather,      // time2col gather + analysis window, read from the raw signal
  LoadGatherPow2,  // same, for a power-of-two transform length
  StoreWindow,     // synthesis window applied as the output is written
  StoreOverlapAdd, // window, then fold the frames back into the signal
};

// A plan takes at most one callback: hipFFT rejects a plan carrying both a load
// and a store, whether or not they come from the same module.
constexpr bool hipfft_callback_is_store(HipFFTCallbackKind kind) {
  return kind == HipFFTCallbackKind::StoreWindow || kind == HipFFTCallbackKind::StoreOverlapAdd;
}

// Attaches `kind` to `plan` so that hipFFT links it into the kernels it
// compiles. Must be called after hipfftCreate and before any MakePlan, which is
// also when the JIT runs, so failures surface at plan creation rather than here.
//
// `cb_slot` is the one-element array holding the device pointer the callback
// receives as its `cbdata`. hipFFT keeps the array itself, not a copy, so it has
// to outlive the plan.
hipfftResult hipfft_set_jit_callback(hipfftHandle plan, HipFFTCallbackKind kind, void** cb_slot);

// Whether hipFFT can actually JIT a callback into its kernels here. Doing so
// goes through hiprtc targeting amdgcnspirv, which older ROCm runtimes cannot
// compile and which no build-time check can see, so this plans a throwaway
// transform once and reports whether that worked.
bool hipfft_callbacks_available();

} // namespace at::native::detail
