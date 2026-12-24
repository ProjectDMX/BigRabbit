#include <c10/cuda/CUDACachingAllocator.h>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <sys/mman.h>
#include <torch/extension.h>

namespace {

// A failed runtime call also leaves the thread's last error set; consume it so torch's next
// launch check does not report this failure as that kernel's own.
void check_cuda(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    cudaGetLastError();
    TORCH_CHECK(false, what, " failed: ", cudaGetErrorString(err));
  }
}

void free_pinned(void *ptr) {
  if (ptr != nullptr) {
    cudaFreeHost(ptr);
  }
}

torch::Tensor create_pinned_tensor_like(torch::Tensor input) {
  TORCH_CHECK(input.device().is_cpu(), "Input tensor must be on CPU");
  TORCH_CHECK(input.layout() == torch::kStrided,
              "Input tensor must have strided layout");

  const auto sizes = input.sizes().vec();
  const auto strides = input.strides().vec();
  const int64_t itemsize = input.element_size();
  TORCH_CHECK(itemsize > 0, "Input tensor element size must be positive");

  const bool is_empty = input.numel() == 0;
  uint64_t storage_elements = is_empty ? 0 : 1;
  for (int64_t i = 0; i < static_cast<int64_t>(sizes.size()); ++i) {
    TORCH_CHECK(strides[i] >= 0, "Negative strides are not supported");
    if (!is_empty) {
      storage_elements += static_cast<uint64_t>(sizes[i] - 1) *
                          static_cast<uint64_t>(strides[i]);
    }
  }

  const uint64_t nbytes = storage_elements * static_cast<uint64_t>(itemsize);
  const size_t alloc_nbytes = static_cast<size_t>(nbytes == 0 ? 1 : nbytes);

  void *data_ptr = nullptr;
  check_cuda(cudaMallocHost(&data_ptr, alloc_nbytes), "cudaMallocHost");

  auto options = input.options().device(torch::kCPU).pinned_memory(true);

  return torch::from_blob(data_ptr, sizes, strides, free_pinned, options);
}

torch::Tensor alloc_pinned_tensor(std::vector<int64_t> sizes,
                                  at::ScalarType dtype) {
  int64_t numel = 1;
  for (const int64_t s : sizes) {
    TORCH_CHECK(s >= 0, "Sizes must be non-negative");
    numel *= s;
  }

  const uint64_t nbytes =
      static_cast<uint64_t>(numel) * c10::elementSize(dtype);
  const size_t alloc_nbytes = static_cast<size_t>(nbytes == 0 ? 1 : nbytes);

  // Portable + mapped: the offload gather kernel reads these banks straight
  // from host memory (zero-copy), which requires device-mapped pinned pages.
  void *data_ptr = nullptr;
  check_cuda(cudaHostAlloc(&data_ptr, alloc_nbytes,
                           cudaHostAllocPortable | cudaHostAllocMapped),
             "cudaHostAlloc");

  auto options = torch::TensorOptions()
                     .dtype(dtype)
                     .device(torch::kCPU)
                     .pinned_memory(true);

  return torch::from_blob(data_ptr, sizes, free_pinned, options);
}

// Staging memory that is only ever copied from: anonymous memory page-locked with
// cudaHostRegister allocates faster and frees several times faster than cudaHostAlloc.
// Not device-mapped, so not for zero-copy reads. No MADV_HUGEPAGE: on a host with fragmented
// memory each huge-page fault compacts synchronously, which stalled allocation and got the
// process killed.
torch::Tensor alloc_registered_tensor(int64_t nbytes) {
  TORCH_CHECK(nbytes >= 0, "Size must be non-negative");
  const size_t length = static_cast<size_t>(nbytes == 0 ? 1 : nbytes);
  void *data_ptr = mmap(nullptr, length, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  TORCH_CHECK(data_ptr != MAP_FAILED, "mmap of ", length, " bytes failed");
  const cudaError_t err = cudaHostRegister(data_ptr, length, cudaHostRegisterDefault);
  if (err != cudaSuccess) {
    munmap(data_ptr, length);
    check_cuda(err, "cudaHostRegister");
  }
  // cudaFreeHost waits for the device before freeing; keep that for copies still in flight.
  auto release = [length](void *ptr) {
    cudaDeviceSynchronize();
    cudaHostUnregister(ptr);
    munmap(ptr, length);
  };
  auto options = torch::TensorOptions()
                     .dtype(torch::kUInt8)
                     .device(torch::kCPU)
                     .pinned_memory(true);
  return torch::from_blob(data_ptr, {nbytes}, release, options);
}

// Pinned host memory is GPU-dereferenceable at its host VA only where UVA identity
// holds (Linux; not Windows/WDDM, where cudaHostRegister'd memory maps to a different
// device address). Zero-copy consumers resolve bank base addresses through these.
bool host_ptr_identity() {
  int device = 0;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  int uva = 0, reg = 0;
  cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, device);
  cudaDeviceGetAttribute(&reg, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
  return uva == 1 && reg == 1;
}

int64_t host_device_ptr(int64_t host_ptr) {
  void *dev_ptr = nullptr;
  check_cuda(cudaHostGetDevicePointer(&dev_ptr, reinterpret_cast<void *>(host_ptr), 0),
             "cudaHostGetDevicePointer (host memory must be pinned+mapped)");
  return reinterpret_cast<int64_t>(dev_ptr);
}

void host_register(int64_t addr, int64_t nbytes) {
  check_cuda(cudaHostRegister(reinterpret_cast<void *>(addr), static_cast<size_t>(nbytes),
                              cudaHostRegisterPortable | cudaHostRegisterMapped),
             "cudaHostRegister");
}

int64_t driver_cuda_version() {
  int version = 0;  // stays 0 when no driver is installed
  check_cuda(cudaDriverGetVersion(&version), "cudaDriverGetVersion");
  return version;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("create_pinned_tensor_like", &create_pinned_tensor_like,
        "Create an exact-size CPU pinned tensor with input's size/stride/dtype");
  m.def("alloc_pinned_tensor", &alloc_pinned_tensor,
        "Allocate an exact-size, uninitialized CPU pinned tensor");
  m.def("alloc_registered_tensor", &alloc_registered_tensor,
        "Allocate a uint8 CPU tensor page-locked with cudaHostRegister");
  m.def("host_ptr_identity", &host_ptr_identity,
        "True if the GPU dereferences pinned host memory at its host VA (UVA identity)");
  m.def("host_device_ptr", &host_device_ptr,
        "Device-visible alias of a pinned+mapped host address");
  m.def("host_register", &host_register,
        "cudaHostRegister an existing host range as portable+mapped");
  m.def("driver_cuda_version", &driver_cuda_version,
        "Max CUDA version the installed NVIDIA driver supports (0 if none)");
  m.def("empty_pool", [](uint64_t first, uint64_t second) {
        c10::cuda::CUDACachingAllocator::emptyCache({first, second});
      }, "Release the free cached segments of one MemPool (torch.cuda.empty_cache empties all)");
}
