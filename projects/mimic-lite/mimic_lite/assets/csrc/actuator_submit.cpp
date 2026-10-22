// Host-only extension: no Python/Torch calls from the persistent helper thread.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace py = pybind11;
using Clock = std::chrono::steady_clock;

static void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw std::runtime_error(std::string("PD/TN CUDA: ") + cudaGetErrorString(code));
}
static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
static double thread_cpu() {
  timespec ts{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
struct Event {
  cudaEvent_t value = nullptr;
  void init(bool timing = false) {
    check(cudaEventCreateWithFlags(&value, timing ? cudaEventDefault : cudaEventDisableTiming));
  }
  ~Event() { if (value) cudaEventDestroy(value); }
  Event() = default;
  Event(const Event&) = delete;
};
struct Sample {
  std::array<Event, 2> start, end;
  bool busy = false;
};

class Submitter {
 public:
  Submitter(int device, const std::vector<uintptr_t>& graphs,
            const std::vector<uintptr_t>& streams, bool dual, bool timing,
            const std::vector<int>& cpus)
      : device_(device), dual_(dual), timing_(timing), cpus_(cpus),
        caller_(std::this_thread::get_id()), caller_pthread_(pthread_self()) {
    if (graphs.size() != 2 || streams.size() != 2 || !graphs[0] || !graphs[1] ||
        !streams[0] || !streams[1] || streams[0] == streams[1])
      throw std::invalid_argument("Expected two graphs and distinct nondefault streams");
    for (int i = 0; i < 2; ++i) {
      graphs_[i] = reinterpret_cast<cudaGraphExec_t>(graphs[i]);
      streams_[i] = reinterpret_cast<cudaStream_t>(streams[i]);
    }
    check(cudaSetDevice(device_));
    producer_ready_.init(); physics_ready_.init();
    for (auto& event : done_) event.init();
    if (timing_) {
      for (auto& sample : samples_)
        for (int i = 0; i < 2; ++i) {
          sample.start[i].init(true); sample.end[i].init(true);
        }
    }
    if (!cpus_.empty()) {
      if (!dual_ || cpus_.size() != 2 || cpus_[0] == cpus_[1])
        throw std::invalid_argument("CPU affinity requires two distinct CPUs and dual mode");
      if (pthread_getaffinity_np(caller_pthread_, sizeof(old_affinity_), &old_affinity_))
        throw std::runtime_error("Cannot read caller CPU affinity");
      for (int cpu : cpus_)
        if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &old_affinity_))
          throw std::invalid_argument("Requested CPU is outside the caller's allowed affinity");
      pin(caller_pthread_, cpus_[0]);
      pinned_ = true;
    }
    main_tid_ = syscall(SYS_gettid);
    try {
      if (dual_) {
        worker_ = std::thread([this] { worker_loop(); });
        std::unique_lock<std::mutex> lock(queue_mutex_);
        condition_.wait(lock, [this] { return started_; });
        if (worker_error_) std::rethrow_exception(worker_error_);
      }
    } catch (...) {
      stop_worker(); restore_affinity(); throw;
    }
  }

  // Both the Python GIL and any GPU-wide synchronization are absent here.
  void submit(uintptr_t producer_handle, uintptr_t physics_handle) {
    std::lock_guard<std::mutex> call_lock(call_mutex_);
    if (closed_) throw std::runtime_error("PD/TN submitter is closed");
    if (std::this_thread::get_id() != caller_)
      throw std::runtime_error("PD/TN submitter must be called by its creating thread");
    auto producer = reinterpret_cast<cudaStream_t>(producer_handle);
    auto physics = reinterpret_cast<cudaStream_t>(physics_handle);
    auto begin = timing_ ? Clock::now() : Clock::time_point{};
    double cpu_begin = timing_ ? thread_cpu() : 0;
    check(cudaSetDevice(device_));
    // Record before waking the worker, so it can only wait on this submission.
    check(cudaEventRecord(producer_ready_.value, producer));
    check(cudaEventRecord(physics_ready_.value, physics));
    sample_index_ = -1;
    if (timing_) {
      for (size_t i = 0; i < samples_.size(); ++i) {
        collect(samples_[i]);
        if (sample_index_ < 0 && !samples_[i].busy) sample_index_ = static_cast<int>(i);
      }
    }
    std::exception_ptr main_error;
    if (dual_) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        worker_error_ = nullptr;
        pending_ = true;
        finished_ = false;
      }
      condition_.notify_one();
      try { launch(0); } catch (...) { main_error = std::current_exception(); }
      auto join_begin = timing_ ? Clock::now() : Clock::time_point{};
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        condition_.wait(lock, [this] { return finished_; });
      }
      if (timing_) {
        stats_["join_wait_s"] += elapsed(join_begin);
        stats_["helper_submit_s"] += worker_wall_;
        stats_["helper_cpu_s"] += worker_cpu_;
      }
      if (main_error) std::rethrow_exception(main_error);
      if (worker_error_) std::rethrow_exception(worker_error_);
    } else {
      launch(0); launch(1);
    }
    // Host join guarantees both NEW done events were recorded before these
    // waits. It does not wait for either GPU graph to finish.
    auto dependencies = timing_ ? Clock::now() : Clock::time_point{};
    for (auto& event : done_) {
      check(cudaStreamWaitEvent(physics, event.value, 0));
      // Prevent the producer overwriting targets/parameters or reading ctrl
      // while either graph still accesses them.
      if (producer != physics) check(cudaStreamWaitEvent(producer, event.value, 0));
    }
    if (timing_) {
      if (sample_index_ >= 0) samples_[sample_index_].busy = true;
      stats_["consumer_wait_enqueue_s"] += elapsed(dependencies);
      stats_["host_submit_s"] += elapsed(begin);
      stats_["caller_cpu_s"] += thread_cpu() - cpu_begin;
    }
    ++calls_;
  }

  void close() {
    std::lock_guard<std::mutex> lock(call_mutex_);
    if (closed_) return;
    closed_ = true;
    stop_worker();
    restore_affinity();
    check(cudaSetDevice(device_));
    // Teardown only; keep graphs, pools and tensor owners alive until here.
    std::exception_ptr error;
    for (auto stream : streams_) {
      try { check(cudaStreamSynchronize(stream)); }
      catch (...) { if (!error) error = std::current_exception(); }
    }
    if (timing_ && !error) for (auto& sample : samples_) collect(sample);
    if (error) std::rethrow_exception(error);
  }

  std::map<std::string, double> stats() {
    std::lock_guard<std::mutex> lock(call_mutex_);
    auto result = stats_;
    result["calls"] = calls_;
    result["main_tid"] = main_tid_;
    result["helper_tid"] = helper_tid_;
    result["host_threads"] = dual_ ? 2 : 1;
    return result;
  }
  ~Submitter() { try { close(); } catch (...) {} }

 private:
  static void pin(pthread_t thread, int cpu) {
    cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(cpu, &mask);
    if (pthread_setaffinity_np(thread, sizeof(mask), &mask))
      throw std::runtime_error("Cannot set requested CPU affinity");
  }
  void restore_affinity() noexcept {
    if (pinned_) {
      pthread_setaffinity_np(caller_pthread_, sizeof(old_affinity_), &old_affinity_);
      pinned_ = false;
    }
  }
  void stop_worker() noexcept {
    { std::lock_guard<std::mutex> lock(queue_mutex_); stopping_ = true; }
    condition_.notify_one();
    if (worker_.joinable()) worker_.join();
  }
  void launch(int group) {
    auto start = timing_ ? Clock::now() : Clock::time_point{};
    check(cudaStreamWaitEvent(streams_[group], producer_ready_.value, 0));
    check(cudaStreamWaitEvent(streams_[group], physics_ready_.value, 0));
    if (sample_index_ >= 0)
      check(cudaEventRecord(samples_[sample_index_].start[group].value, streams_[group]));
    check(cudaGraphLaunch(graphs_[group], streams_[group]));
    if (sample_index_ >= 0)
      check(cudaEventRecord(samples_[sample_index_].end[group].value, streams_[group]));
    check(cudaEventRecord(done_[group].value, streams_[group]));
    // Only the caller mutates stats_; worker returns its own timing via join.
    if (timing_ && group == 0) stats_["group0_submit_s"] += elapsed(start);
    if (timing_ && group == 1 && !dual_) stats_["group1_submit_s"] += elapsed(start);
  }
  void collect(Sample& sample) {
    if (!sample.busy) return;
    for (auto& event : sample.end) {
      auto code = cudaEventQuery(event.value);
      if (code == cudaErrorNotReady) return;
      check(code);
    }
    for (int group = 0; group < 2; ++group) {
      float ms = 0;
      check(cudaEventElapsedTime(&ms, sample.start[group].value, sample.end[group].value));
      stats_[group ? "group1_gpu_s" : "group0_gpu_s"] += ms * .001;
    }
    ++stats_["gpu_samples"];
    sample.busy = false;
  }
  void worker_loop() noexcept {
    try {
      check(cudaSetDevice(device_));
      if (!cpus_.empty()) pin(pthread_self(), cpus_[1]);
      helper_tid_ = syscall(SYS_gettid);
    } catch (...) { worker_error_ = std::current_exception(); }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      started_ = true;
    }
    condition_.notify_one();
    if (worker_error_) return;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        condition_.wait(lock, [this] { return pending_ || stopping_; });
        if (stopping_) return;
        pending_ = false;
      }
      auto start = timing_ ? Clock::now() : Clock::time_point{};
      double cpu_begin = timing_ ? thread_cpu() : 0;
      try { launch(1); } catch (...) { worker_error_ = std::current_exception(); }
      if (timing_) {
        worker_wall_ = elapsed(start);
        worker_cpu_ = thread_cpu() - cpu_begin;
      }
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        finished_ = true;
      }
      condition_.notify_one();
    }
  }

  int device_;
  bool dual_, timing_, closed_ = false, pinned_ = false;
  std::vector<int> cpus_;
  std::thread::id caller_;
  pthread_t caller_pthread_;
  cpu_set_t old_affinity_{};
  std::array<cudaGraphExec_t, 2> graphs_{};
  std::array<cudaStream_t, 2> streams_{};
  Event producer_ready_, physics_ready_;
  std::array<Event, 2> done_;
  std::array<Sample, 16> samples_;
  int sample_index_ = -1;
  std::thread worker_;
  std::mutex call_mutex_, queue_mutex_;
  std::condition_variable condition_;
  bool started_ = false, pending_ = false, finished_ = true, stopping_ = false;
  std::exception_ptr worker_error_;
  double worker_wall_ = 0, worker_cpu_ = 0;
  long main_tid_ = 0, helper_tid_ = 0;
  uint64_t calls_ = 0;
  std::map<std::string, double> stats_;
};

PYBIND11_MODULE(MIMIC_ACTUATOR_SUBMIT_MODULE, module) {
  py::class_<Submitter>(module, "Submitter")
      .def(py::init<int, const std::vector<uintptr_t>&, const std::vector<uintptr_t>&,
                    bool, bool, const std::vector<int>&>(), py::call_guard<py::gil_scoped_release>())
      .def("submit", &Submitter::submit, py::call_guard<py::gil_scoped_release>())
      .def("close", &Submitter::close, py::call_guard<py::gil_scoped_release>())
      .def("stats", &Submitter::stats);
}
