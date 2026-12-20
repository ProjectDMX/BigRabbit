// Disk-backed row store: fixed-width rows read straight from checkpoint shard tensors
// through an extent table (row i of extent e at extent_base[e] + i * row_stride).
// One caller at a time, no locks. Duplicate rows in one read share ONE disk read;
// no RAM cache and no per-sequence state. Callers supply row ids.
//
// Adapted under Apache-2.0. See NOTICE for source and revision.
// Local changes: typed read_rows/close/stats API; the PLE hash subclass is dropped
// because BigRabbit computes row ids on the GPU with the model's own hash.
//
// Platform seams: TableFile (O_DIRECT + pread), BatchReader (io_uring, pread-pool fallback),
// cumemop_* (stream memory operations resolved from libcuda at runtime).

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#define ROW_STORE_HAS_IO_URING 1
#else
#define ROW_STORE_HAS_IO_URING 0
#endif

#include <torch/extension.h>

namespace py = pybind11;

namespace {

constexpr int64_t kPage = 4096;
constexpr int64_t kSpanMax = 2 * kPage;  // a row is <= one page, so it spans at most two
constexpr unsigned kBatchEntries = 64;
// fio on this class of disk: pread saturates at ~16 threads; more only adds latency
constexpr unsigned kReaderThreads = 16;

// Stream memops for the captured-graph wait on a host flag, resolved from the driver at runtime.
using CuMemOp64Fn = int (*)(void *stream, unsigned long long addr, unsigned long long value,
                            unsigned int flags);
CuMemOp64Fn g_cu_write64 = nullptr;
CuMemOp64Fn g_cu_wait64 = nullptr;
constexpr unsigned kCuWaitValueGeq = 0x0;
constexpr unsigned kCuWriteDefault = 0x0;

bool cumemop_resolve() {
  static bool resolved = [] {
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) return false;
    g_cu_write64 = reinterpret_cast<CuMemOp64Fn>(dlsym(h, "cuStreamWriteValue64_v2"));
    if (g_cu_write64 == nullptr)
      g_cu_write64 = reinterpret_cast<CuMemOp64Fn>(dlsym(h, "cuStreamWriteValue64"));
    g_cu_wait64 = reinterpret_cast<CuMemOp64Fn>(dlsym(h, "cuStreamWaitValue64_v2"));
    if (g_cu_wait64 == nullptr)
      g_cu_wait64 = reinterpret_cast<CuMemOp64Fn>(dlsym(h, "cuStreamWaitValue64"));
    return g_cu_write64 != nullptr && g_cu_wait64 != nullptr;
  }();
  return resolved;
}

// WAIT(>=1) then RESET: resetting first would race a fast host signal and deadlock the stream.
void memop_wait_reset(uintptr_t stream, uintptr_t flag_addr) {
  if (!cumemop_resolve() ||
      g_cu_wait64(reinterpret_cast<void *>(stream), flag_addr, 1, kCuWaitValueGeq) != 0 ||
      g_cu_write64(reinterpret_cast<void *>(stream), flag_addr, 0, kCuWriteDefault) != 0)
    throw std::runtime_error("stream memops rejected; set BIGRABBIT_ROW_STORE_SYNC=gate");
}

// Host side: release a pending WAIT (a release-store of 1).
void signal_flag(uintptr_t flag_addr) {
  __atomic_store_n(reinterpret_cast<int64_t *>(flag_addr), int64_t{1}, __ATOMIC_RELEASE);
}

uint8_t *page_aligned_alloc(size_t bytes) {
  void *p = nullptr;
  if (posix_memalign(&p, kPage, bytes) != 0) throw std::bad_alloc();
  return static_cast<uint8_t *>(p);
}

// ---- TableFile: platform seam for on-disk files ----

// Read at least need bytes; len is the larger aligned span the request must keep.
// Resuming past need is not safe: a read that crossed EOF ends at an unaligned offset.
void pread_min(int fd, uint8_t *buf, int64_t len, int64_t need, int64_t off) {
  int64_t done = 0;
  while (done < need) {
    ssize_t got = ::pread(fd, buf + done, len - done, off + done);
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("pread: ") + std::strerror(errno));
    }
    if (got == 0) break;
    done += got;
  }
  if (done < need)
    throw std::runtime_error("short read at offset " + std::to_string(off) + ": got " +
                             std::to_string(done) + " of " + std::to_string(need));
}

class TableFile {
 public:
  explicit TableFile(const std::string &path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    direct_ = fd_ >= 0;
    if (fd_ < 0) {
      fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      direct_ = false;
    }
    if (fd_ < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
      ::close(fd_);
      throw std::runtime_error(path + ": fstat: " + std::strerror(errno));
    }
    size_ = st.st_size;
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
  }

  ~TableFile() {
    if (fd_ >= 0) ::close(fd_);
  }

  TableFile(const TableFile &) = delete;
  TableFile &operator=(const TableFile &) = delete;

  bool direct_io() const { return direct_; }
  int native_fd() const { return fd_; }
  int64_t size() const { return size_; }

  // keep buffered fallback reads out of the page cache; a no-op under direct I/O
  void discard_cache(int64_t off, int64_t len) const {
    if (!direct_) posix_fadvise(fd_, off, len, POSIX_FADV_DONTNEED);
  }

 private:
  int fd_ = -1;
  bool direct_ = false;
  int64_t size_ = 0;
};

// ---- BatchReader: platform seam for parallel positioned reads ----

// Pipelined: at most capacity() reads in flight; wait_one() returns a finished tag to refill.
class BatchReader {
 public:
  virtual ~BatchReader() = default;
  virtual std::string name() const = 0;
  virtual unsigned capacity() const = 0;
  virtual void submit(unsigned tag, int fd, uint8_t *buf, int64_t len, int64_t need,
                      int64_t off) = 0;
  virtual unsigned wait_one() = 0;
  // reap every in-flight read so stale completions cannot leak into the next read
  virtual void drain() noexcept = 0;
};

class ThreadPoolBatchReader final : public BatchReader {
 public:
  ThreadPoolBatchReader() {
    // these threads block on I/O, not compute, so the core count is only a default
    unsigned n = std::max(1u, std::min(kReaderThreads, std::thread::hardware_concurrency()));
    if (const char *env = std::getenv("BIGRABBIT_ROW_STORE_READER_THREADS")) {
      // kBatchEntries is the submit depth, so threads past it never get a read
      const int v = std::atoi(env);
      if (v > 0) n = std::min((unsigned)v, kBatchEntries);
    }
    for (unsigned i = 0; i < n; i++) workers_.emplace_back([this] { work(); });
  }

  ~ThreadPoolBatchReader() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (auto &w : workers_) w.join();
  }

  std::string name() const override { return "pread-pool x" + std::to_string(workers_.size()); }
  unsigned capacity() const override { return kBatchEntries; }

  void submit(unsigned tag, int fd, uint8_t *buf, int64_t len, int64_t need,
              int64_t off) override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(Req{tag, fd, buf, len, need, off});
      in_flight_++;
    }
    work_cv_.notify_one();
  }

  unsigned wait_one() override {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return !done_.empty(); });
    Done d = std::move(done_.front());
    done_.pop_front();
    in_flight_--;
    if (!d.error.empty()) throw std::runtime_error(d.error);
    return d.tag;
  }

  void drain() noexcept override {
    // wait out all in-flight reads: a late worker write must not race the slot's reuse
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return done_.size() == in_flight_; });
    in_flight_ = 0;
    done_.clear();
  }

 private:
  struct Req {
    unsigned tag;
    int fd;
    uint8_t *buf;
    int64_t len;
    int64_t need;
    int64_t off;
  };
  struct Done {
    unsigned tag;
    std::string error;
  };

  void work() {
    for (;;) {
      Req r;
      {
        std::unique_lock<std::mutex> lock(mu_);
        work_cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        r = queue_.front();
        queue_.pop_front();
      }
      Done d{r.tag, {}};
      try {
        pread_min(r.fd, r.buf, r.len, r.need, r.off);
      } catch (const std::exception &e) {
        d.error = e.what();
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        done_.push_back(std::move(d));
      }
      done_cv_.notify_one();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  std::deque<Req> queue_;
  std::deque<Done> done_;
  size_t in_flight_ = 0;
  bool stop_ = false;
};

#if ROW_STORE_HAS_IO_URING

// Minimal single-issuer io_uring: submit up to `entries` reads, wait for all.
class IoUringBatchReader final : public BatchReader {
 public:
  IoUringBatchReader() = default;

  bool init(unsigned entries) {
    struct io_uring_params p{};
    fd_ = (int)syscall(__NR_io_uring_setup, entries, &p);
    if (fd_ < 0) return false;
    sq_size_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_size_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) sq_size_ = cq_size_ = std::max(sq_size_, cq_size_);
    sq_ptr_ = mmap(nullptr, sq_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                   IORING_OFF_SQ_RING);
    if (sq_ptr_ == MAP_FAILED) return false;
    cq_ptr_ = (p.features & IORING_FEAT_SINGLE_MMAP)
                  ? sq_ptr_
                  : mmap(nullptr, cq_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         fd_, IORING_OFF_CQ_RING);
    if (cq_ptr_ == MAP_FAILED) return false;
    sqes_size_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = (io_uring_sqe *)mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
    if (sqes_ == MAP_FAILED) return false;

    auto at = [&](void *base, uint32_t off) { return (uint8_t *)base + off; };
    sq_tail_ = (uint32_t *)at(sq_ptr_, p.sq_off.tail);
    sq_mask_ = (uint32_t *)at(sq_ptr_, p.sq_off.ring_mask);
    sq_array_ = (uint32_t *)at(sq_ptr_, p.sq_off.array);
    cq_head_ = (uint32_t *)at(cq_ptr_, p.cq_off.head);
    cq_tail_ = (uint32_t *)at(cq_ptr_, p.cq_off.tail);
    cq_mask_ = (uint32_t *)at(cq_ptr_, p.cq_off.ring_mask);
    cqes_ = (io_uring_cqe *)at(cq_ptr_, p.cq_off.cqes);
    entries_ = p.sq_entries;
    lens_.assign(entries_, 0);
    iovs_.resize(entries_);
    sq_shadow_tail_ = *sq_tail_;
    return true;
  }

  ~IoUringBatchReader() override {
    if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sqes_size_);
    if (cq_ptr_ && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_size_);
    if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_size_);
    if (fd_ >= 0) ::close(fd_);
  }

  std::string name() const override { return "io_uring"; }
  unsigned capacity() const override { return entries_; }

  void submit(unsigned tag, int fd, uint8_t *buf, int64_t len, int64_t need,
              int64_t off) override {
    io_uring_sqe *sqe = &sqes_[sq_shadow_tail_ & *sq_mask_];
    std::memset(sqe, 0, sizeof(*sqe));
    // READV, not READ: the build sysroot's io_uring header predates IORING_OP_READ
    iovs_[tag] = iovec{buf, (size_t)len};
    sqe->opcode = IORING_OP_READV;
    sqe->fd = fd;
    sqe->addr = (uint64_t)(uintptr_t)&iovs_[tag];
    sqe->len = 1;
    sqe->off = (uint64_t)off;
    sqe->user_data = tag;
    sq_array_[sq_shadow_tail_ & *sq_mask_] = sq_shadow_tail_ & *sq_mask_;
    sq_shadow_tail_++;
    __atomic_store_n(sq_tail_, sq_shadow_tail_, __ATOMIC_RELEASE);
    lens_[tag] = need;
    to_submit_++;
    in_flight_++;
  }

  unsigned wait_one() override {
    for (;;) {
      uint32_t head = *cq_head_;
      uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
      if (head != ctail) {
        const io_uring_cqe &cqe = cqes_[head & *cq_mask_];
        const unsigned tag = (unsigned)cqe.user_data;
        const int res = cqe.res;
        __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
        in_flight_--;
        if (res < 0)
          throw std::runtime_error(std::string("io_uring read: ") + std::strerror(-res));
        if (res < lens_[tag]) throw std::runtime_error("io_uring short read");
        return tag;
      }
      const unsigned to_submit = to_submit_;
      long rc = syscall(__NR_io_uring_enter, fd_, to_submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("io_uring_enter: ") + std::strerror(errno));
      }
      // partial submission is legal (signal, transient alloc); the rest stay in the ring
      to_submit_ = to_submit - (unsigned)rc;
    }
  }

  void drain() noexcept override {
    while (in_flight_ > 0) {
      uint32_t head = *cq_head_;
      uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
      if (head != ctail) {
        __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
        in_flight_--;
        continue;
      }
      const unsigned to_submit = to_submit_;
      long rc = syscall(__NR_io_uring_enter, fd_, to_submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        if (errno == EINTR) continue;
        // reads still target the bounce buffer; reusing or freeing it would corrupt memory
        std::fprintf(stderr, "row store: io_uring drain failed (%s); aborting\n", std::strerror(errno));
        std::abort();
      }
      to_submit_ = to_submit - (unsigned)rc;
    }
  }

 private:
  int fd_ = -1;
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  io_uring_sqe *sqes_ = nullptr;
  size_t sq_size_ = 0, cq_size_ = 0, sqes_size_ = 0;
  uint32_t *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  uint32_t *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  io_uring_cqe *cqes_ = nullptr;
  unsigned entries_ = 0;
  uint32_t sq_shadow_tail_ = 0;
  unsigned to_submit_ = 0;
  unsigned in_flight_ = 0;
  std::vector<int64_t> lens_;
  std::vector<iovec> iovs_;
};

#endif  // ROW_STORE_HAS_IO_URING

std::unique_ptr<BatchReader> make_batch_reader(bool use_io_uring) {
#if ROW_STORE_HAS_IO_URING
  if (use_io_uring) {
    auto ring = std::make_unique<IoUringBatchReader>();
    if (ring->init(kBatchEntries)) return ring;
  }
#else
  (void)use_io_uring;
#endif
  return std::make_unique<ThreadPoolBatchReader>();
}

// ---- row store (platform-free) ----

class RowStore {
  struct Extent {
    const TableFile *file;
    int64_t base;
  };

 public:
  RowStore(std::vector<std::string> paths, std::vector<int64_t> extent_file,
           std::vector<int64_t> extent_base, int64_t rows_per_extent, int64_t row_bytes,
           int64_t row_stride, bool use_io_uring)
      : row_bytes_(row_bytes), row_stride_(row_stride), rows_per_extent_(rows_per_extent) {
    if (row_bytes_ <= 0 || row_stride_ < row_bytes_ || rows_per_extent_ <= 0)
      throw std::runtime_error("row store geometry: want row_bytes > 0, row_stride >= row_bytes, rows_per_extent > 0");
    if (row_bytes_ > kPage)
      throw std::runtime_error("row_bytes " + std::to_string(row_bytes_) +
                               " exceeds a page; bounce slots assume one-page rows");
    if (extent_file.size() != extent_base.size() || extent_file.empty())
      throw std::runtime_error("row store geometry: extent_file and extent_base must be equal-length and non-empty");
    for (const std::string &p : paths)
      files_.push_back(std::make_unique<TableFile>(p));
    const int64_t extent_bytes = (rows_per_extent_ - 1) * row_stride_ + row_bytes_;
    for (size_t e = 0; e < extent_file.size(); e++) {
      const int64_t fi = extent_file[e];
      const int64_t base = extent_base[e];
      if (fi < 0 || fi >= (int64_t)files_.size())
        throw std::runtime_error("row store geometry: extent " + std::to_string(e) +
                                 " names file " + std::to_string(fi) + " of " +
                                 std::to_string(files_.size()));
      if (base < 0 || base + extent_bytes > files_[fi]->size())
        throw std::runtime_error(paths[fi] + ": extent needs [" + std::to_string(base) + ", " +
                                 std::to_string(base + extent_bytes) + "), file has " +
                                 std::to_string(files_[fi]->size()) + " bytes");
      extents_.push_back(Extent{files_[fi].get(), base});
    }
    reader_ = make_batch_reader(use_io_uring);
    bounce_ = page_aligned_alloc((size_t)reader_->capacity() * kSpanMax);
  }

  ~RowStore() { close(); }

  RowStore(const RowStore &) = delete;
  RowStore &operator=(const RowStore &) = delete;

  int64_t row_bytes() const { return row_bytes_; }
  int64_t total_rows() const { return (int64_t)extents_.size() * rows_per_extent_; }

  // Row i of out receives the payload of ids[i]; order and duplicates are preserved.
  void read_rows(const torch::Tensor &ids, const torch::Tensor &out) {
    TORCH_CHECK(reader_ != nullptr, "row store is closed");
    TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == torch::kInt64 && ids.dim() == 1 &&
                    ids.is_contiguous(),
                "ids must be a contiguous CPU int64 vector");
    const int64_t n = ids.size(0);
    TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == torch::kUInt8 && out.dim() == 2 &&
                    out.size(0) == n && out.size(1) == row_bytes_ && out.is_contiguous(),
                "out must be a contiguous CPU uint8 [", n, ", ", row_bytes_, "] tensor");
    const int64_t *rows = ids.data_ptr<int64_t>();
    uint8_t *dst = out.data_ptr<uint8_t>();
    const int64_t total = total_rows();
    for (int64_t i = 0; i < n; i++)
      TORCH_CHECK_INDEX(rows[i] >= 0 && rows[i] < total, "row id ", rows[i], " outside [0, ",
                        total, ")");
    py::gil_scoped_release release;
    for (int64_t i = 0; i < n; i++) request_row(rows[i], dst + i * row_bytes_);
    requested_rows_ += n;
    unique_rows_ += (int64_t)pending_.size();
    flush_pending();
  }

  // reader first: a still-running read must not land in freed bounce memory
  void close() {
    reader_.reset();
    free(bounce_);
    bounce_ = nullptr;
    extents_.clear();
    files_.clear();
  }

  std::string io_backend() const {
    TORCH_CHECK(reader_ != nullptr, "row store is closed");
    size_t direct = 0;
    for (const auto &f : files_) direct += f->direct_io() ? 1 : 0;
    std::string s = reader_->name();
    if (direct == files_.size()) return s + ", O_DIRECT";
    return s + ", buffered " + std::to_string(files_.size() - direct) + "/" +
           std::to_string(files_.size()) + " files";
  }

  py::dict stats() const {
    py::dict d;
    d["requested_rows"] = requested_rows_;
    d["unique_rows"] = unique_rows_;
    d["read_bytes"] = read_bytes_;
    return d;
  }

 private:
  struct Pending {
    const TableFile *file;
    int64_t read_off;
    int64_t read_len;
    int64_t row_off;  // row payload start inside the read buffer
    std::vector<uint8_t *> dsts;
  };

  // Queue dst on this read's pending batch; duplicate rows fan out from one read.
  void request_row(int64_t row_id, uint8_t *dst) {
    auto pit = pending_index_.find(row_id);
    if (pit != pending_index_.end()) {
      pending_[pit->second].dsts.push_back(dst);
      return;
    }
    const Extent &ext = extents_[row_id / rows_per_extent_];
    const int64_t off = ext.base + (row_id % rows_per_extent_) * row_stride_;
    Pending p{ext.file, off, row_bytes_, 0, {dst}};
    if (ext.file->direct_io()) {
      // full aligned span even past EOF; truncating would break direct-I/O alignment
      p.read_off = off & ~(kPage - 1);
      p.row_off = off - p.read_off;
      p.read_len = ((off + row_bytes_ + kPage - 1) & ~(kPage - 1)) - p.read_off;
    }
    pending_index_.emplace(row_id, pending_.size());
    pending_.push_back(std::move(p));
  }

  // Read every pending row in reader-capacity batches and fan out the copies.
  void flush_pending() {
    if (pending_.empty()) return;
    struct Cleanup {
      RowStore *s;
      ~Cleanup() {
        s->pending_.clear();
        s->pending_index_.clear();
      }
    } cleanup{this};

    const unsigned cap = reader_->capacity();
    const size_t total = pending_.size();
    std::vector<size_t> tag_pending(cap);
    size_t next = 0;
    auto submit_slot = [&](unsigned tag) {
      const Pending &p = pending_[next];
      tag_pending[tag] = next++;
      reader_->submit(tag, p.file->native_fd(), bounce_ + (size_t)tag * kSpanMax, p.read_len,
                      p.row_off + row_bytes_, p.read_off);
    };
    try {
      for (unsigned tag = 0; tag < std::min((size_t)cap, total); tag++) submit_slot(tag);
      for (size_t completed = 0; completed < total; completed++) {
        const unsigned tag = reader_->wait_one();
        const Pending &p = pending_[tag_pending[tag]];
        const uint8_t *row = bounce_ + (size_t)tag * kSpanMax + p.row_off;
        for (uint8_t *dst : p.dsts) std::memcpy(dst, row, row_bytes_);
        read_bytes_ += p.read_len;
        p.file->discard_cache(p.read_off, p.read_len);
        if (next < total) submit_slot(tag);
      }
    } catch (...) {
      reader_->drain();
      throw;
    }
  }

  int64_t row_bytes_, row_stride_, rows_per_extent_;
  std::vector<std::unique_ptr<TableFile>> files_;
  std::vector<Extent> extents_;
  std::unique_ptr<BatchReader> reader_;
  uint8_t *bounce_ = nullptr;
  int64_t requested_rows_ = 0, unique_rows_ = 0, read_bytes_ = 0;

  std::vector<Pending> pending_;
  std::unordered_map<int64_t, size_t> pending_index_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<RowStore>(m, "RowStore")
      .def(py::init<std::vector<std::string>, std::vector<int64_t>, std::vector<int64_t>,
                    int64_t, int64_t, int64_t, bool>(),
           py::arg("paths"), py::arg("extent_file"), py::arg("extent_base"),
           py::arg("rows_per_extent"), py::arg("row_bytes"), py::arg("row_stride"),
           py::arg("use_io_uring") = true)
      .def("read_rows", &RowStore::read_rows, py::arg("ids_cpu"), py::arg("out_cpu"))
      .def("close", &RowStore::close, py::call_guard<py::gil_scoped_release>())
      .def("io_backend", &RowStore::io_backend)
      .def("stats", &RowStore::stats)
      .def_property_readonly("row_bytes", &RowStore::row_bytes)
      .def_property_readonly("total_rows", &RowStore::total_rows);
  m.def("memop_wait_reset", &memop_wait_reset, py::arg("stream"), py::arg("flag_addr"));
  m.def("signal_flag", &signal_flag, py::arg("flag_addr"));
}
