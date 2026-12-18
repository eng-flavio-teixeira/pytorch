#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

// Fused stft/istft on hipFFT. The framing and the analysis window ride in the
// transform's load callback, and the synthesis window in its store callback, so
// the framed tensor the decomposition would build is never materialized.
//
// The override is registered here rather than through a CUDA dispatch entry in
// native_functions.yaml so that nothing under native/cuda has to know the path
// exists: this translation unit is only compiled for ROCm, so on a CUDA build
// _stft_r2c and _istft_c2r keep their CompositeExplicitAutograd implementation.
//
// This file is hand-written for ROCm and is not produced by hipify: everything
// under */hip/* is in the ignore list of tools/amd_build/build_amd.py.

#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/SpectralOpsUtils.h>
#include <ATen/native/hip/HipFFTPlanCache.h>
#include <c10/util/env.h>
#include <torch/library.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_istft_c2r_backward_native.h>
#include <ATen/ops/_istft_c2r_native.h>
#include <ATen/ops/_stft_r2c_backward_native.h>
#include <ATen/ops/_stft_r2c_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/zeros.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace at::native {

using namespace at::native::detail;

namespace {

double fft_normalization_scale(int64_t normalization, int64_t signal_numel) {
  const auto norm = static_cast<fft_norm_mode>(normalization);
  if (norm == fft_norm_mode::none) {
    return 1.0;
  }
  const double denom = norm == fft_norm_mode::by_root_n
      ? std::sqrt(static_cast<double>(signal_numel))
      : static_cast<double>(signal_numel);
  return 1.0 / denom;
}

// Gathering inside the transform costs a fixed setup per call and a little per
// element, and saves writing and re-reading the framed tensor. The two break
// even around 2^24 framed elements on gfx1030: below that stft runs in well
// under a millisecond and the unfused path is quicker, above it the fused one
// pulls ahead. The balance is bandwidth dependent, hence the override. istft
// has no matching floor: its store callback leaves the access pattern alone, so
// it wins at every size.
int64_t stft_min_elements() {
  static const int64_t value = [] {
    const auto env = c10::utils::get_env("TORCH_ROCM_HIPFFT_STFT_MIN_ELEMENTS");
    return env.has_value() ? std::stoll(*env) : int64_t{1} << 24;
  }();
  return value;
}

// Largest index a callback can form, since they all do their arithmetic in 32
// bits. Anything bigger is split into chunks of channels that each fit. The
// override exists so the split can be tested: the real limit is 16 GiB of
// float, which is more memory than most cards have.
int64_t stft_index_limit() {
  static const int64_t value = [] {
    const auto env = c10::utils::get_env("TORCH_ROCM_HIPFFT_INDEX_LIMIT");
    return env.has_value() ? std::stoll(*env) : int64_t{std::numeric_limits<uint32_t>::max()};
  }();
  return value;
}

// `extra_scale` rides along in the plan's scale factor, for callers whose
// transform carries a constant the normalization does not account for.
Tensor stft_r2c_hipfft(const Tensor& self, int64_t n_fft, int64_t hop_length, int64_t n_frames,
                       const Tensor& window, bool onesided, int64_t normalization,
                       double extra_scale = 1.0) {
  // Single precision only: hipFFT takes the callback's element type from the
  // plan, and the SPIR-V module only defines the float entry points.
  if (self.dim() != 2 || hop_length <= 0 || self.scalar_type() != ScalarType::Float) {
    return {};
  }
  // The callback indexes the window out to n_fft, so nothing shorter can be
  // broadcast the way the unfused multiply would.
  if (window.defined() &&
      (window.scalar_type() != ScalarType::Float || window.dim() != 1 || window.numel() != n_fft)) {
    return {};
  }

  const int64_t batch = self.size(0);
  if (batch <= 0 || n_frames <= 0) {
    return {};
  }

  const int64_t framed_elements = batch * n_frames * n_fft;
  if (framed_elements < stft_min_elements() || !hipfft_callbacks_available()) {
    return {};
  }

  auto signal = self;
  // The callback walks the signal with unit stride, stepping between channels
  // by a single unsigned offset. A zero channel stride is fine -- that is what
  // an expanded signal means -- but a negative one cannot be represented.
  if (signal.stride(1) != 1 || signal.stride(0) < 0) {
    signal = signal.contiguous();
  }
  // Same over-alignment requirement as the unfused R2C path: the real input is
  // read as if it were complex.
  const int64_t complex_size = 2 * self.element_size();
  if (reinterpret_cast<std::uintptr_t>(signal.const_data_ptr()) % complex_size != 0) {
    signal = signal.clone(MemoryFormat::Contiguous);
  }

  // The callbacks do their index arithmetic in 32 bits, so both the offset
  // hipFFT hands out and the signal index it is mapped to have to fit. Channels
  // are independent, so a transform too big for that is run as several, each
  // over a block of channels with the pointers advanced to its start. One
  // channel that does not fit on its own is past what this can split.
  const int64_t index_limit = stft_index_limit();
  const int64_t frame_span = (n_frames - 1) * hop_length + n_fft;
  if (n_frames * n_fft > index_limit || frame_span > index_limit) {
    return {};
  }
  int64_t chunk = index_limit / (n_frames * n_fft);
  if (signal.stride(0) > 0) {
    chunk = std::min(chunk, 1 + (index_limit - frame_span) / signal.stride(0));
  }
  chunk = std::min(chunk, batch);

  // Folding an all-ones window in is exact, and keeps this to one code path.
  const auto window_ = window.defined() ? window.contiguous() : at::ones({n_fft}, self.options());

  const int64_t out_last = onesided ? n_fft / 2 + 1 : n_fft;
  auto output = at::empty({batch, n_frames, out_last},
                          self.options().dtype(c10::toComplexType(self.scalar_type())));

  uint32_t n_fft_log2 = 0;
  while ((int64_t{1} << n_fft_log2) < n_fft) {
    ++n_fft_log2;
  }
  const bool pow2 = (int64_t{1} << n_fft_log2) == n_fft;

  HipFFTCallbackData cb_data = {};
  cb_data.window = window_.const_data_ptr<float>();
  cb_data.n_fft = static_cast<uint32_t>(n_fft);
  cb_data.n_frames = static_cast<uint32_t>(n_frames);
  cb_data.hop = static_cast<uint32_t>(hop_length);
  cb_data.signal_stride = static_cast<uint32_t>(signal.stride(0));
  cb_data.n_fft_log2 = n_fft_log2;

  // Normalization rides along in the plan rather than as a second pass over the
  // output, which for stft is as much data as the transform itself writes.
  const auto* in = signal.const_data_ptr<float>();
  auto* out = output.mutable_data_ptr<c10::complex<float>>();
  for (int64_t c0 = 0; c0 < batch; c0 += chunk) {
    const int64_t n = std::min(chunk, batch - c0);
    HipFFTParams params(n_fft, n * n_frames, /*in_stride=*/1, /*in_distance=*/n_fft,
        /*out_stride=*/1, /*out_distance=*/output.stride(1), HipFFTTransformType::R2C,
        ScalarType::Float,
        pow2 ? HipFFTCallbackKind::LoadGatherPow2 : HipFFTCallbackKind::LoadGather,
        extra_scale * fft_normalization_scale(normalization, n_fft));
    run_hipfft_plan(params, in + c0 * signal.stride(0), out + c0 * output.stride(0), &cb_data,
                    self.device().index());
  }

  if (!onesided) {
    at::native::_fft_fill_with_conjugate_symmetry_(output, {2});
  }
  return output;
}

// Adjoint of stft_r2c_hipfft. The transform is the same inverse C2R istft runs,
// because the adjoint of a onesided R2C is a C2R whose interior bins are halved
// -- the bins the forward dropped are the conjugates of the ones it kept, so
// each of those carries its mirror's gradient too. The store callback then
// windows each frame and folds it into the signal, which is what keeps the
// framed gradient from ever being written.
Tensor stft_r2c_backward_hipfft(const Tensor& grad_output, int64_t n_fft, int64_t hop_length,
                                int64_t n_frames, const Tensor& window, bool onesided,
                                int64_t normalization, int64_t signal_length) {
  // Without onesided the adjoint is an inverse C2C and a real(), not a C2R, so
  // there is no transform here to hang the callback off.
  if (!onesided || grad_output.dim() != 3 || hop_length <= 0 ||
      grad_output.scalar_type() != ScalarType::ComplexFloat) {
    return {};
  }
  if (window.defined() &&
      (window.scalar_type() != ScalarType::Float || window.dim() != 1 || window.numel() != n_fft)) {
    return {};
  }

  const int64_t batch = grad_output.size(0);
  if (batch <= 0 || n_frames <= 0 || grad_output.size(1) != n_frames ||
      grad_output.size(2) != n_fft / 2 + 1 || signal_length <= 0) {
    return {};
  }

  const int64_t framed_elements = batch * n_frames * n_fft;
  if (framed_elements < stft_min_elements() || !hipfft_callbacks_available()) {
    return {};
  }
  // Frames overlap, so the fold accumulates with atomics and the summation
  // order is whatever the hardware picks. The unfused path has a defined order.
  if (globalContext().deterministicAlgorithms()) {
    return {};
  }

  // Split into blocks of channels that each fit the callback's 32-bit indexing,
  // as the forward does.
  const int64_t index_limit = stft_index_limit();
  if (n_frames * n_fft > index_limit || signal_length > index_limit) {
    return {};
  }
  const int64_t chunk =
      std::min({index_limit / (n_frames * n_fft), index_limit / signal_length, batch});

  // Halving the interior bins is also what gives hipFFT the private input a C2R
  // needs, since it may destroy what it reads (gh-34551). The destination is
  // spelled out rather than left to the multiply, because the plan reads it as
  // packed (frame, bin) blocks and a multiply hands back whatever layout the
  // gradient came in with -- transposed, when an stft feeds an istft.
  auto scale = at::full({n_fft / 2 + 1}, 0.5, grad_output.options().dtype(ScalarType::Float));
  scale.narrow(0, 0, 1).fill_(1.0);
  if (n_fft % 2 == 0) {
    scale.narrow(0, n_fft / 2, 1).fill_(1.0);
  }
  auto input = at::empty(grad_output.sizes(), grad_output.options());
  at::mul_out(input, grad_output, scale);

  const auto window_ =
      window.defined() ? window.contiguous() : at::ones({n_fft}, scale.options());
  auto signal = at::zeros({batch, signal_length}, scale.options());
  // The store callback sends every element to `signal`, but hipFFT still needs
  // an output buffer: for some transform lengths rocFFT borrows it as scratch
  // between kernels instead of asking for a work area. Measured on rocFFT
  // 1.0.41: untouched at n_fft 512, 4096 and 8192, fully written at 16384 and
  // at 7000 but not 8000, so there is no shape of it that is safe to shrink.
  auto discard = at::empty({chunk * n_frames * n_fft}, scale.options());

  HipFFTCallbackData cb_data = {};
  cb_data.window = window_.const_data_ptr<float>();
  cb_data.n_fft = static_cast<uint32_t>(n_fft);
  cb_data.n_frames = static_cast<uint32_t>(n_frames);
  cb_data.hop = static_cast<uint32_t>(hop_length);
  cb_data.signal_stride = static_cast<uint32_t>(signal_length);

  const auto* in = input.const_data_ptr<c10::complex<float>>();
  auto* signal_base = signal.mutable_data_ptr<float>();
  for (int64_t c0 = 0; c0 < batch; c0 += chunk) {
    const int64_t n = std::min(chunk, batch - c0);
    // The destination is the one thing a chunk cannot inherit: it rides in the
    // callback data rather than in the execute call.
    cb_data.signal = signal_base + c0 * signal_length;
    HipFFTParams params(n_fft, n * n_frames, /*in_stride=*/1, /*in_distance=*/input.stride(1),
        /*out_stride=*/1, /*out_distance=*/n_fft, HipFFTTransformType::C2R, ScalarType::Float,
        HipFFTCallbackKind::StoreOverlapAdd, fft_normalization_scale(normalization, n_fft));
    run_hipfft_plan(params, in + c0 * input.stride(0), discard.mutable_data_ptr(), &cb_data,
                    grad_output.device().index());
  }
  return signal;
}

// Adjoint of istft_c2r_hipfft, which is the stft forward in disguise. The
// gradient reaches here as the overlapping view of the signal that the fold's
// own adjoint produced, so windowing it and transforming it is exactly the
// gather stft does -- same callback, same plan shape, and the frames never have
// to be written out. What is left over is the conjugate-symmetry doubling,
// which folds into the plan's scale factor.
Tensor istft_c2r_backward_hipfft(const Tensor& grad_output, int64_t n_fft, const Tensor& window,
                                 int64_t normalization) {
  if (grad_output.dim() != 3 || grad_output.size(2) != n_fft) {
    return {};
  }
  // The gather reads the signal with unit stride and steps between frames by
  // one offset, so anything else about the layout it cannot describe. A
  // contiguous gradient lands here too, as the degenerate hop == n_fft case.
  const int64_t hop_length = grad_output.stride(1);
  if (grad_output.stride(2) != 1 || hop_length <= 0 || grad_output.stride(0) < 0) {
    return {};
  }

  const int64_t channels = grad_output.size(0);
  const int64_t n_frames = grad_output.size(1);
  const int64_t span = (n_frames - 1) * hop_length + n_fft;
  const auto signal = grad_output.as_strided({channels, span}, {grad_output.stride(0), 1});

  // Every bin whose mirror falls outside the onesided range carries that
  // mirror's gradient as well, so the interior doubles. Doubling in the plan
  // and halving the two bins that keep their value costs two small writes
  // rather than a pass over the whole spectrum, and both scales are exact.
  auto out = stft_r2c_hipfft(signal, n_fft, hop_length, n_frames, window, /*onesided=*/true,
                             normalization, /*extra_scale=*/2.0);
  if (!out.defined()) {
    return {};
  }
  out.narrow(2, 0, 1).mul_(0.5);
  if (n_fft % 2 == 0) {
    out.narrow(2, out.size(2) - 1, 1).mul_(0.5);
  }
  return out;
}

Tensor istft_c2r_hipfft(const Tensor& self, int64_t n_fft, const Tensor& window,
                        int64_t normalization) {
  // Single precision only, for the same reason as the stft side.
  if (self.dim() != 3 || self.scalar_type() != ScalarType::ComplexFloat ||
      window.scalar_type() != ScalarType::Float || window.dim() != 1 ||
      window.numel() != n_fft) {
    return {};
  }

  const int64_t channels = self.size(0);
  const int64_t n_frames = self.size(1);
  if (channels <= 0 || n_frames <= 0 || self.size(2) != n_fft / 2 + 1) {
    return {};
  }
  // The callback does its index arithmetic in 32 bits, so split into blocks of
  // channels that fit, as the stft side does.
  const int64_t index_limit = stft_index_limit();
  if (n_frames * n_fft > index_limit) {
    return {};
  }
  const int64_t chunk = std::min(index_limit / (n_frames * n_fft), channels);
  if (!hipfft_callbacks_available()) {
    return {};
  }

  auto output = at::empty({channels, n_frames, n_fft},
                          self.options().dtype(c10::toRealValueType(self.scalar_type())));
  // Complex to real transforms may overwrite their input even when they are not
  // in-place (gh-34551), so always hand hipFFT a private copy. The copy also
  // settles the layout, since istft arrives here on a transpose.
  const auto input = self.clone(MemoryFormat::Contiguous);
  const auto window_ = window.contiguous();

  HipFFTCallbackData cb_data = {};
  cb_data.window = window_.const_data_ptr<float>();
  cb_data.n_fft = static_cast<uint32_t>(n_fft);

  const auto* in = input.const_data_ptr<c10::complex<float>>();
  auto* out = output.mutable_data_ptr<float>();
  for (int64_t c0 = 0; c0 < channels; c0 += chunk) {
    const int64_t n = std::min(chunk, channels - c0);
    HipFFTParams params(n_fft, n * n_frames, /*in_stride=*/1,
        /*in_distance=*/input.stride(1), /*out_stride=*/1, /*out_distance=*/n_fft,
        HipFFTTransformType::C2R, ScalarType::Float, HipFFTCallbackKind::StoreWindow,
        fft_normalization_scale(normalization, n_fft));
    run_hipfft_plan(params, in + c0 * input.stride(0), out + c0 * output.stride(0), &cb_data,
                    self.device().index());
  }
  return output;
}

Tensor _stft_r2c_hip(const Tensor& self, int64_t n_fft, int64_t hop_length, int64_t n_frames,
                     const std::optional<Tensor>& window_opt, bool onesided,
                     int64_t normalization) {
  c10::MaybeOwned<Tensor> window_maybe_owned = at::borrow_from_optional_tensor(window_opt);
  auto fused = stft_r2c_hipfft(self, n_fft, hop_length, n_frames, *window_maybe_owned, onesided,
                               normalization);
  if (fused.defined()) {
    return fused;
  }
  return at::native::_stft_r2c(self, n_fft, hop_length, n_frames, window_opt, onesided,
                               normalization);
}

Tensor _stft_r2c_backward_hip(const Tensor& grad_output, int64_t n_fft, int64_t hop_length,
                              int64_t n_frames, const std::optional<Tensor>& window_opt,
                              bool onesided, int64_t normalization, int64_t signal_length) {
  c10::MaybeOwned<Tensor> window_maybe_owned = at::borrow_from_optional_tensor(window_opt);
  auto fused = stft_r2c_backward_hipfft(grad_output, n_fft, hop_length, n_frames,
                                        *window_maybe_owned, onesided, normalization,
                                        signal_length);
  if (fused.defined()) {
    return fused;
  }
  return at::native::_stft_r2c_backward(grad_output, n_fft, hop_length, n_frames, window_opt,
                                        onesided, normalization, signal_length);
}

Tensor _istft_c2r_hip(const Tensor& self, int64_t n_fft, const Tensor& window,
                      int64_t normalization) {
  auto fused = istft_c2r_hipfft(self, n_fft, window, normalization);
  if (fused.defined()) {
    return fused;
  }
  return at::native::_istft_c2r(self, n_fft, window, normalization);
}

Tensor _istft_c2r_backward_hip(const Tensor& grad_output, int64_t n_fft, const Tensor& window,
                               int64_t normalization) {
  auto fused = istft_c2r_backward_hipfft(grad_output, n_fft, window, normalization);
  if (fused.defined()) {
    return fused;
  }
  return at::native::_istft_c2r_backward(grad_output, n_fft, window, normalization);
}

} // namespace (anonymous)

// HIP masquerades as CUDA, so this is the key the fused path has to claim. It
// wins over the CompositeExplicitAutograd implementation, which stays in place
// as the fallback these entry points call when the transform does not qualify.
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
  m.impl("_stft_r2c", TORCH_FN(_stft_r2c_hip));
  m.impl("_stft_r2c_backward", TORCH_FN(_stft_r2c_backward_hip));
  m.impl("_istft_c2r", TORCH_FN(_istft_c2r_hip));
  m.impl("_istft_c2r_backward", TORCH_FN(_istft_c2r_backward_hip));
}

} // namespace at::native
