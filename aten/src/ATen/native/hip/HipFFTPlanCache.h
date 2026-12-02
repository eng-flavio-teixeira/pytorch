#pragma once

// Plan cache for the fused stft/istft path. The device callbacks it attaches
// live in hipfft/Callbacks.hip; see HipFFTCallbacks.h for the host side.
//
// Deliberately separate from CuFFTPlanCache.h: that cache is on the hot path of
// every FFT in PyTorch, and would have to grow a callback kind in its key to
// serve a path that only ever issues a batched 1-D R2C/C2R transform.
//
// This file is hand-written for ROCm and is not produced by hipify: everything
// under */hip/* is in the ignore list of tools/amd_build/build_amd.py.

#include <ATen/core/Tensor.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/native/hip/CuFFTUtils.h>
#include <ATen/native/hip/HipFFTCallbacks.h>
#include <ATen/native/hip/hipfft/CallbackData.h>
#include <ATen/native/utils/ParamsHash.h>

#include <hipfft/hipfft.h>

#include <cstring>
#include <list>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace at::native::detail {

enum class HipFFTTransformType : int8_t {
  R2C,
  C2R,
};

// Key of the plan cache. stft and istft only ever ask for a batched 1-D
// transform over the last dimension, so one length plus a stride/distance pair
// per side fully describes the layout.
struct HipFFTParams {
  int64_t signal_size_;  // length of the real side of the transform
  int64_t batch_;
  int64_t in_stride_, in_distance_;
  int64_t out_stride_, out_distance_;
  // Folded into the transform rather than run as a second pass over the output.
  double scale_factor_;
  // The stream the plan is bound to. In the key because hipFFT latches the
  // callback's data pointer into the plan at MakePlan, so a plan and the buffer
  // it reads parameters from are one unit, and that buffer is rewritten in
  // place per call. One plan per stream keeps those rewrites ordered against
  // the executions that read them without any cross-stream synchronization.
  hipStream_t stream_;
  // hipFFT links the callback into the kernels it compiles for the plan, so two
  // plans differing only by this are different plans.
  HipFFTCallbackKind callback_kind_;
  HipFFTTransformType fft_type_;
  ScalarType value_type_;

  HipFFTParams() = default;

  HipFFTParams(int64_t signal_size, int64_t batch, int64_t in_stride, int64_t in_distance,
      int64_t out_stride, int64_t out_distance, HipFFTTransformType fft_type,
      ScalarType value_type, HipFFTCallbackKind callback_kind = HipFFTCallbackKind::None,
      double scale_factor = 1.0) {
    // Padding bits must be zeroed for hashing
    std::memset(this, 0, sizeof(*this));
    signal_size_ = signal_size;
    batch_ = batch;
    in_stride_ = in_stride;
    in_distance_ = in_distance;
    out_stride_ = out_stride;
    out_distance_ = out_distance;
    scale_factor_ = scale_factor;
    // Read here rather than taken from the caller so that the key can never
    // disagree with the stream HipFFTConfig binds the plan to.
    stream_ = at::cuda::getCurrentCUDAStream();
    fft_type_ = fft_type;
    value_type_ = value_type;
    callback_kind_ = callback_kind;
  }
};

static_assert(std::is_trivial_v<HipFFTParams>);

class HipFFTHandle {
  hipfftHandle plan_ = 0;

 public:
  HipFFTHandle() = default;
  HipFFTHandle(const HipFFTHandle&) = delete;
  HipFFTHandle& operator=(const HipFFTHandle&) = delete;

  hipfftHandle& get() { return plan_; }
  const hipfftHandle& get() const { return plan_; }

  ~HipFFTHandle() {
    if (plan_ != 0) {
      hipfftDestroy(plan_);
    }
  }
};

// Owns a planned transform, the size of the work area it needs, and the device
// buffer its callback reads parameters out of. Value type of the plan cache.
class HipFFTConfig {
 public:
  HipFFTConfig(const HipFFTConfig&) = delete;
  HipFFTConfig& operator=(HipFFTConfig const&) = delete;

  explicit HipFFTConfig(const HipFFTParams& params);

  hipfftHandle plan() const { return plan_.get(); }
  size_t workspace_size() const { return ws_size_; }

  // Makes `data` the parameters the plan's callback will read, uploading it
  // only when it differs from what the buffer already holds. The callback
  // dereferences the window pointer on the device at execution time, so a
  // descriptor that compares equal describes the current window whatever has
  // happened to its contents, and skipping the upload is always safe.
  void set_callback_data(const HipFFTCallbackData& data);

 private:
  HipFFTHandle plan_;
  size_t ws_size_ = 0;
  // hipFFT keeps this array itself rather than a copy of it, so it has to
  // outlive the plan.
  void* cb_slot_[1] = {nullptr};
  Tensor cb_buffer_;
  HipFFTCallbackData cb_host_{};  // what cb_buffer_ currently holds
  bool cb_valid_ = false;
};

constexpr int64_t HIPFFT_FUSED_DEFAULT_CACHE_SIZE = 4096;

// Mirrors CuFFTParamsLRUCache. Not thread-safe; callers must hold `mutex`.
class HipFFTParamsLRUCache {
 public:
  using kv_t = typename std::pair<HipFFTParams, HipFFTConfig>;
  using map_t = typename std::unordered_map<std::reference_wrapper<HipFFTParams>,
                                            typename std::list<kv_t>::iterator,
                                            ParamsHash<HipFFTParams>,
                                            ParamsEqual<HipFFTParams>>;

  HipFFTParamsLRUCache() : _max_size(HIPFFT_FUSED_DEFAULT_CACHE_SIZE) {}

  // Non-const because callers go on to rewrite the config's callback buffer.
  HipFFTConfig& lookup(HipFFTParams params) {
    AT_ASSERT(_max_size > 0);

    auto map_it = _cache_map.find(params);
    if (map_it != _cache_map.end()) {
      _usage_list.splice(_usage_list.begin(), _usage_list, map_it->second);
      return map_it->second->second;
    }

    if (_usage_list.size() >= _max_size) {
      auto last = _usage_list.end();
      last--;
      _cache_map.erase(last->first);
      _usage_list.pop_back();
    }

    _usage_list.emplace_front(std::piecewise_construct, std::forward_as_tuple(params),
                              std::forward_as_tuple(params));
    auto kv_it = _usage_list.begin();
    _cache_map.emplace(std::piecewise_construct, std::forward_as_tuple(kv_it->first),
                       std::forward_as_tuple(kv_it));
    return kv_it->second;
  }

  void clear() {
    _cache_map.clear();
    _usage_list.clear();
  }

  std::mutex mutex;

 private:
  std::list<kv_t> _usage_list;
  map_t _cache_map;
  size_t _max_size;
};

// Runs `params` on the current stream, reading `in` and writing `out`. When the
// plan carries a callback, `cb_data` is the parameter block it reads.
void run_hipfft_plan(const HipFFTParams& params, const void* in, void* out,
                     const HipFFTCallbackData* cb_data, DeviceIndex device_index);

} // namespace at::native::detail
