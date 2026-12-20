// Allocator behind the prefill activation pools (torch.cuda.MemPool + CUDAPluggableAllocator).
// Large segments stay within the contiguous range backed by expert slots and runtime loans.
// The 2 MiB segments of PyTorch's small pool come from cudaMalloc'd
// chunks reused across pools instead: components cache small tensors across calls (index
// plans, chunk indices), and those must not keep arena blocks from going back to the experts.
// Each pool is a generation; a deleted pool is emptied until none of its segments is left.
#include <cuda_runtime_api.h>
#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <sys/types.h>
#include <vector>

namespace {

constexpr size_t kAlign = 512;
constexpr size_t kSmallSegment = 2 << 20;  // PyTorch's small-pool segment

enum class Kind { kArena, kSmall };
struct Segment {
  size_t bytes;
  Kind kind;
  int64_t generation;
};

std::mutex mu;
uintptr_t base = 0;
size_t claimed = 0;  // bytes mapped for this prefill
size_t fixed = 0;
PyObject *extend = nullptr;  // owned by the active, thread-local allocation scope
size_t top = 0;      // next free arena offset
int64_t generation = 0;
std::map<uintptr_t, Segment> live;
std::map<int64_t, size_t> outstanding;  // generation -> live segments
std::vector<void *> small_free;

size_t arena_live_end() {
  size_t end = 0;
  for (const auto &[ptr, seg] : live) {
    if (seg.kind == Kind::kArena) {
      end = ptr + seg.bytes - base;
    }
  }
  return end;
}

void *keep(void *ptr, size_t bytes, Kind kind) {
  if (ptr != nullptr) {
    live[reinterpret_cast<uintptr_t>(ptr)] = {bytes, kind, generation};
    ++outstanding[generation];
  }
  return ptr;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) void *br_arena_alloc(ssize_t size, int, cudaStream_t) {
  std::unique_lock<std::mutex> lock(mu);
  const size_t bytes = static_cast<size_t>(size);
  void *ptr = nullptr;
  if (bytes <= kSmallSegment) {
    if (!small_free.empty()) {
      ptr = small_free.back();
      small_free.pop_back();
    } else if (cudaMalloc(&ptr, kSmallSegment) != cudaSuccess) {
      return nullptr;
    }
    return keep(ptr, kSmallSegment, Kind::kSmall);
  }
  const size_t rounded = (bytes + kAlign - 1) / kAlign * kAlign;
  if (top + rounded > claimed) {
    // A small eager batch may have claimed only part of the fixed expert prefix.
    const size_t start = claimed < fixed ? std::max(fixed, top) : top;
    lock.unlock();
    size_t capacity;
    {
      pybind11::gil_scoped_acquire gil;
      capacity = pybind11::handle(extend)(start + rounded - fixed).cast<size_t>();
    }
    lock.lock();
    TORCH_CHECK_WITH(OutOfMemoryError, start + rounded <= fixed + capacity,
                     "prefill needs ", rounded, " bytes with ", start, " of ",
                     fixed + capacity, " bytes occupied in the shared pool");
    if (claimed >= fixed) {
      claimed = fixed + capacity;
    }
    top = start;
  }
  ptr = reinterpret_cast<void *>(base + top);
  top += rounded;
  return keep(ptr, rounded, Kind::kArena);
}

__attribute__((visibility("default"))) void br_arena_free(void *ptr, size_t, cudaStream_t) {
  std::lock_guard<std::mutex> lock(mu);
  const auto it = live.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == live.end()) {
    return;
  }
  const Segment seg = it->second;
  live.erase(it);
  if (--outstanding[seg.generation] == 0) {
    outstanding.erase(seg.generation);
  }
  if (seg.kind == Kind::kSmall) {
    small_free.push_back(ptr);
  } else {
    top = arena_live_end();
  }
}

// Arena base and the bytes claimed from its start.
__attribute__((visibility("default"))) void br_arena_set(uintptr_t address, size_t bytes,
                                                        size_t prefix, PyObject *grow) {
  std::lock_guard<std::mutex> lock(mu);
  base = address;
  claimed = bytes;
  fixed = prefix;
  extend = grow;
}

// Segments allocated from now on belong to pool ``g``.
__attribute__((visibility("default"))) void br_arena_begin(int64_t g) {
  std::lock_guard<std::mutex> lock(mu);
  generation = g;
}

// Live segments of pool ``g``.
__attribute__((visibility("default"))) size_t br_arena_outstanding(int64_t g) {
  std::lock_guard<std::mutex> lock(mu);
  const auto it = outstanding.find(g);
  return it == outstanding.end() ? 0 : it->second;
}

// End offset of the highest live arena segment: the arena bytes that cannot be given back yet.
__attribute__((visibility("default"))) size_t br_arena_live_end() {
  std::lock_guard<std::mutex> lock(mu);
  return top;
}

}  // extern "C"
