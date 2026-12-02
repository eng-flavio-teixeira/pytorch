#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/native/hip/HipFFTPlanCache.h>

#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif

#include <memory>
#include <mutex>
#include <vector>

namespace at::native::detail {

HipFFTConfig::HipFFTConfig(const HipFFTParams& params) {
  TORCH_CHECK(params.value_type_ == ScalarType::Float,
      "the fused hipFFT path is single precision only, got ", params.value_type_);

  CUFFT_CHECK(hipfftCreate(&plan_.get()));
  // Work areas come from the caching allocator per execution, the way the main
  // cuFFT path does it, so hipFFT must not allocate one itself.
  CUFFT_CHECK(hipfftSetAutoAllocation(plan_.get(), 0));
  // Safe to do once rather than per execution because the stream is part of the
  // cache key.
  CUFFT_CHECK(hipfftSetStream(plan_.get(), params.stream_));

  if (params.scale_factor_ != 1.0) {
    CUFFT_CHECK(hipfftExtPlanScaleFactor(plan_.get(), params.scale_factor_));
  }

  if (params.callback_kind_ != HipFFTCallbackKind::None) {
    // Allocated before the callback is attached because hipFFT latches
    // cb_slot_[0] into the plan at MakePlan; the address cannot change later,
    // and repointing the slot afterwards has no effect.
    cb_buffer_ = at::empty({sizeof(HipFFTCallbackData)}, at::device(at::kCUDA).dtype(at::kByte));
    cb_slot_[0] = cb_buffer_.mutable_data_ptr();
    CUFFT_CHECK(hipfft_set_jit_callback(plan_.get(), params.callback_kind_, cb_slot_));
  }

  const bool r2c = params.fft_type_ == HipFFTTransformType::R2C;
  const long long complex_len = params.signal_size_ / 2 + 1;
  long long n[1] = {params.signal_size_};
  long long inembed[1] = {r2c ? params.signal_size_ : complex_len};
  long long onembed[1] = {r2c ? complex_len : params.signal_size_};
  CUFFT_CHECK(hipfftXtMakePlanMany(plan_.get(), /*rank=*/1, n,
      inembed, params.in_stride_, params.in_distance_, r2c ? HIP_R_32F : HIP_C_32F,
      onembed, params.out_stride_, params.out_distance_, r2c ? HIP_C_32F : HIP_R_32F,
      params.batch_, &ws_size_, HIP_C_32F));
}

void HipFFTConfig::set_callback_data(const HipFFTCallbackData& data) {
  if (cb_valid_ && std::memcmp(&cb_host_, &data, sizeof(data)) == 0) {
    return;
  }
  // A pageable source is staged by the runtime before the call returns, so
  // `data` needs no lifetime beyond this statement and no pinned buffer has to
  // be kept alive and recycled. For 24 bytes that measures the same as a copy
  // out of pinned memory and does not synchronize the stream.
  C10_HIP_CHECK(hipMemcpyAsync(cb_buffer_.mutable_data_ptr(), &data, sizeof(data),
      hipMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()));
  cb_host_ = data;
  cb_valid_ = true;
}

namespace {

std::vector<std::unique_ptr<HipFFTParamsLRUCache>> plan_caches;
std::mutex plan_caches_mutex;

HipFFTParamsLRUCache& get_plan_cache(DeviceIndex device_index) {
  std::lock_guard<std::mutex> guard(plan_caches_mutex);
  AT_ASSERT(device_index >= 0);

  if (device_index >= static_cast<DeviceIndex>(plan_caches.size())) {
    plan_caches.resize(device_index + 1);
  }
  if (!plan_caches[device_index]) {
    plan_caches[device_index] = std::make_unique<HipFFTParamsLRUCache>();
  }
  return *plan_caches[device_index];
}

} // namespace (anonymous)

void run_hipfft_plan(const HipFFTParams& params, const void* in, void* out,
                     const HipFFTCallbackData* cb_data, DeviceIndex device_index) {
  auto& plan_cache = get_plan_cache(device_index);
  std::lock_guard<std::mutex> guard(plan_cache.mutex);
  auto& config = plan_cache.lookup(params);

  // The plan already knows its stream; only the work area changes per call, so
  // that it can come from the caching allocator and be reused elsewhere once
  // this execution retires.
  Tensor workspace;
  if (config.workspace_size() > 0) {
    workspace = at::empty({static_cast<int64_t>(config.workspace_size())},
                          at::device(at::kCUDA).dtype(at::kByte));
    CUFFT_CHECK(hipfftSetWorkArea(config.plan(), workspace.mutable_data_ptr()));
  }

  if (cb_data != nullptr) {
    config.set_callback_data(*cb_data);
  }

  const int direction =
      params.fft_type_ == HipFFTTransformType::R2C ? HIPFFT_FORWARD : HIPFFT_BACKWARD;
  CUFFT_CHECK(hipfftXtExec(config.plan(), const_cast<void*>(in), out, direction));
}

} // namespace at::native::detail
