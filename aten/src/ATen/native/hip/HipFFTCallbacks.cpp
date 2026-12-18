#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/native/hip/HipFFTCallbacks.h>

#include <c10/util/Exception.h>
#include <c10/util/env.h>

#include <hipfft/hipfftXt.h>

#ifdef USE_HIPFFT_CALLBACKS
#include <ATen/native/hip/hipfft_callbacks_spirv.h>
#endif

namespace at::native::detail {

#ifdef USE_HIPFFT_CALLBACKS

namespace {

const char* hipfft_callback_symbol(HipFFTCallbackKind kind) {
  switch (kind) {
    case HipFFTCallbackKind::LoadGather:
      return "at_hipfft_load_gather";
    case HipFFTCallbackKind::LoadGatherPow2:
      return "at_hipfft_load_gather_pow2";
    case HipFFTCallbackKind::StoreWindow:
      return "at_hipfft_store_window";
    case HipFFTCallbackKind::StoreOverlapAdd:
      return "at_hipfft_store_overlap_add";
    case HipFFTCallbackKind::None:
      break;
  }
  TORCH_INTERNAL_ASSERT(false, "no hipFFT callback symbol for kind ", static_cast<int>(kind));
}

// The load callbacks read the real input of an R2C transform, the store
// callbacks write the real output of a C2R one.
hipfftXtCallbackType hipfft_callback_type(HipFFTCallbackKind kind) {
  return hipfft_callback_is_store(kind) ? HIPFFT_CB_ST_REAL : HIPFFT_CB_LD_REAL;
}

} // namespace (anonymous)

hipfftResult hipfft_set_jit_callback(hipfftHandle plan, HipFFTCallbackKind kind, void** cb_slot) {
  return hipfftXtSetJITCallback(plan, hipfft_callback_symbol(kind), kHipFFTCallbackSPIRV,
      kHipFFTCallbackSPIRVSize, hipfft_callback_type(kind), cb_slot);
}

bool hipfft_callbacks_available() {
  static const bool available = [] {
    if (c10::utils::check_env("TORCH_ROCM_DISABLE_HIPFFT_CALLBACKS") == true) {
      return false;
    }
    // rocFFT below 1.0.41 returns wrong results for batched 1-D transforms whose
    // length has a large prime factor, which is exactly the shape stft issues:
    // one transform per frame, batched over every frame and channel. hipFFT
    // first offered hipfftXtSetJITCallback one release earlier, so the probe
    // below would happily light the fused path up on top of that bug. The
    // version has to be the runtime's, not the one this was built against, and
    // hipfftGetVersion reports rocFFT's as major * 10000 + minor * 100 + patch.
    constexpr int kMinRocFFTVersion = 10041;
    int rocfft_version = 0;
    if (hipfftGetVersion(&rocfft_version) != HIPFFT_SUCCESS ||
        rocfft_version < kMinRocFFTVersion) {
      return false;
    }
    // Making the plan is what compiles the callback, so a throwaway plan answers
    // the question without anything having to run on the device. Shaped like the
    // transform stft issues, to keep the probe on the path it is predicting.
    constexpr long long kNFFT = 64;
    constexpr long long kOutLen = kNFFT / 2 + 1;
    void* cb_slot[1] = {nullptr};

    hipfftHandle plan = 0;
    if (hipfftCreate(&plan) != HIPFFT_SUCCESS) {
      return false;
    }
    bool ok = hipfftSetAutoAllocation(plan, 0) == HIPFFT_SUCCESS &&
        hipfft_set_jit_callback(plan, HipFFTCallbackKind::LoadGather, cb_slot) == HIPFFT_SUCCESS;
    if (ok) {
      long long n[1] = {kNFFT};
      long long inembed[1] = {kNFFT};
      long long onembed[1] = {kOutLen};
      size_t work_size = 0;
      ok = hipfftXtMakePlanMany(plan, 1, n, inembed, 1, kNFFT, HIP_R_32F, onembed, 1, kOutLen,
               HIP_C_32F, /*batch=*/1, &work_size, HIP_C_32F) == HIPFFT_SUCCESS;
    }
    hipfftDestroy(plan);
    return ok;
  }();
  return available;
}

#else

hipfftResult hipfft_set_jit_callback(hipfftHandle, HipFFTCallbackKind, void**) {
  TORCH_INTERNAL_ASSERT(false, "PyTorch was built without hipFFT callback support");
}

bool hipfft_callbacks_available() {
  return false;
}

#endif

} // namespace at::native::detail
