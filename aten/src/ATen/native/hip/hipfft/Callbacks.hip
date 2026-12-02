// Device-side hipFFT JIT callbacks for the stft/istft fusion path.
//
// This file is not part of any normal HIP translation unit. It is compiled on
// its own to SPIR-V (see cmake/HipFFTCallbacks.cmake) and the resulting module
// is handed to hipfftXtSetJITCallback, which links the named symbol into the
// kernels compiled for the plan. Nothing here is reachable from host code, so
// it lives outside the native/hip glob.
//
// The signatures are hipfftJITCallbackLoadR and hipfftJITCallbackStoreR from
// hipfftXt.h, with hipfftReal spelled as float so this stays independent of the
// hipFFT headers:
//   float load_cb(void* data, unsigned long long offset, void* cbdata, void* sharedMem)
//   void store_cb(void* data, unsigned long long offset, float element, void* cbdata, void* sharedMem)
// where offset is an index into the layout declared on the plan.
//
// The gather callbacks exploit the fact that hipFFT only ever uses `offset` to
// index the pointer it is given: pass the raw signal instead of a framed buffer
// and the frames are read straight out of it, so time2col never runs.

#include <ATen/native/hip/hipfft/CallbackData.h>

#include <hip/hip_runtime.h>

using at::native::detail::HipFFTCallbackData;

// Gather one element of frame `f` of channel `c` out of the raw signal and
// apply the analysis window.
extern "C" __device__ float at_hipfft_load_gather(
    void* data, unsigned long long offset, void* cbdata, void*) {
  const HipFFTCallbackData* d = static_cast<const HipFFTCallbackData*>(cbdata);
  const float* in = static_cast<const float*>(data);
  const unsigned off = static_cast<unsigned>(offset);
  const unsigned k = off / d->n_fft;  // frame index, flattened over channels
  const unsigned i = off - k * d->n_fft;
  const unsigned c = k / d->n_frames;
  const unsigned f = k - c * d->n_frames;
  return in[c * d->signal_stride + f * d->hop + i] * d->window[i];
}

// Same, for a power-of-two transform length, where the division collapses to a
// shift and a mask.
extern "C" __device__ float at_hipfft_load_gather_pow2(
    void* data, unsigned long long offset, void* cbdata, void*) {
  const HipFFTCallbackData* d = static_cast<const HipFFTCallbackData*>(cbdata);
  const float* in = static_cast<const float*>(data);
  const unsigned off = static_cast<unsigned>(offset);
  const unsigned k = off >> d->n_fft_log2;
  const unsigned i = off & (d->n_fft - 1);
  const unsigned c = k / d->n_frames;
  const unsigned f = k - c * d->n_frames;
  return in[c * d->signal_stride + f * d->hop + i] * d->window[i];
}

// istft: apply the synthesis window as the C2R output is written, instead of in
// a separate pass over the frames. Each output element is written once, so this
// stays bit-exact and deterministic.
extern "C" __device__ void at_hipfft_store_window(
    void* data, unsigned long long offset, float element, void* cbdata, void*) {
  const HipFFTCallbackData* d = static_cast<const HipFFTCallbackData*>(cbdata);
  float* out = static_cast<float*>(data);
  out[offset] = element * d->window[static_cast<unsigned>(offset) % d->n_fft];
}

// stft backward: window each frame and fold it straight back into the signal,
// so neither the framed gradient nor the overlap-add pass is ever written out.
// `data` is ignored; the destination is `signal` and the caller must zero it
// first. Overlapping frames land on the same element, hence the atomic, which
// is why this is the one callback whose result depends on scheduling order.
extern "C" __device__ void at_hipfft_store_overlap_add(
    void* data, unsigned long long offset, float element, void* cbdata, void*) {
  const HipFFTCallbackData* d = static_cast<const HipFFTCallbackData*>(cbdata);
  const unsigned off = static_cast<unsigned>(offset);
  const unsigned k = off / d->n_fft;
  const unsigned i = off - k * d->n_fft;
  const unsigned c = k / d->n_frames;
  const unsigned f = k - c * d->n_frames;
  atomicAdd(&d->signal[c * d->signal_stride + f * d->hop + i], element * d->window[i]);
}
