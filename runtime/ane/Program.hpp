#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ane {

// An IOSurface the GPU and the Neural Engine share, each row padded to 64 bytes, and the Metal buffer over it.
struct Surface final {
  enum class Element : uint8_t { Float16, Int8 };

  [[nodiscard]] static Surface create(metal::MetalBackend &backend, uint32_t rows, uint32_t width,
                                      Element element);
  // One over the start of a Shared buffer's memory, which holds such rows
  // already, without a copy. Throws if macOS does not lay it there, as over
  // memory that does not start a page. It keeps the buffer.
  [[nodiscard]] static Surface over(const metal::MetalBuffer &memory, uint32_t rows, uint32_t width, Element element);
  // The bytes of a row, and the whole pages such a surface takes.
  [[nodiscard]] static uint32_t rowBytes(uint32_t width, Element element) noexcept;
  [[nodiscard]] static uint64_t bytes(uint32_t rows, uint32_t width, Element element) noexcept;

  [[nodiscard]] static const char *milType(Element element) noexcept;
  // The MIL strides of the leading `rows` rows, and the tensor_buffer type of their leading `width` elements.
  [[nodiscard]] std::string strides(uint32_t rows) const;
  [[nodiscard]] std::string bufferType(uint32_t rows, uint32_t width) const;

  std::shared_ptr<void> surface;
  metal::MetalBuffer buffer;
  Element element = Element::Float16;
  uint32_t strideBytes = 0;
};

// A blob of one fp16 constant: MIL's BLOBFILE(path = string("@model_path/weights.bin"), offset = kConstantOffset).
inline constexpr uint64_t kConstantOffset = 64;
[[nodiscard]] std::vector<uint8_t> constantBlob(std::span<const _Float16> values);

// Parts of a program's MIL. An fp16 constant is written exactly: MIL rounds it to
// the nearest one.
[[nodiscard]] std::string fp16(double value);
// The dimensions of `rows` rows of `width` values.
[[nodiscard]] std::string dimensions(uint64_t rows, uint64_t width);
// `rotation`, the constant tensor: for each block of so many channels a matrix.
[[nodiscard]] std::string rotationConstant(uint32_t channels, uint32_t block);
// `to`, the channels of `from` multiplied by it, block by block, both fp16
// [1, channels, 1, width].
[[nodiscard]] std::string rotationProduct(const std::string &to, const std::string &from, uint32_t channels,
                                          uint32_t block, uint32_t width);

// splash-ane in the per-user cache directory, where programs keep their
// sources and recall() keeps what remember() wrote. Throws if macOS names no
// per-user cache directory.
[[nodiscard]] std::filesystem::path cacheDirectory();

// Why no Program can run in this process, none when one can; compiles nothing.
[[nodiscard]] std::optional<std::string> unavailable();

// Limits::interrupted() ended the wait: the caller stopped, the service did not fail.
class Interrupted final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The service failed to compile, load or evaluate a program; not a timeout or a missing interface.
class Refused final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// A MIL program loaded on the Neural Engine through the private AppleNeuralEngine client. Its
// functions share one allocation for intermediate values, sized by the largest.
class Program final {
public:
  // The widest dimension of a function that every Neural Engine compiles: some
  // compilers refuse one past 16,384. An M3 Max's on macOS 27.2.1 compiles an
  // int8 [1, 1, N, K] weight dequantized and multiplied at N = 16,384 and
  // refuses N = 16,385 for K of 128, 512 and 2,560, and refuses every function
  // of 16,896 channels, which compile once cut to 16,384 (#1062); an M6's on
  // macOS 27.0 compiles them.
  static constexpr uint32_t kWidest = 16384;
  // The most evaluations the client holds in flight for a program (its queue
  // depth, macOS 26.5 and 27.0). A command that queues more as the GPU starts
  // it would wait 10 s on its client and fail.
  static constexpr uint32_t kMostInFlight = 127;
  // The longest cold compile measured, the M6's of the language models' program
  // of 13 functions at 26 units, and how long the service may take to compile
  // and load one: four times that, so that a busy Mac still finishes and only a
  // service that stopped answering runs out of it.
  static constexpr auto kLongestCompile = std::chrono::seconds(52), kCompileLimit = std::chrono::seconds(210);

  // How long a caller waits for the service to compile, load or unload a
  // program, and what it asks between the slices of that wait: true ends the
  // wait with Interrupted, the limit with "the Neural Engine did not answer
  // within N s", or while another process has the program compiled with "the
  // Neural Engine's program was not compiled within N s". The service's work for
  // every Program in the process runs in turn on one queue, so a wait also covers
  // the work queued before it. Work whose caller stopped waiting runs to its end,
  // and a program whose constructor gave up on it is unloaded then.
  struct Limits final {
    AwakeClock::duration limit;
    std::function<bool()> interrupted;
  };

  // `weights` is the blob file the program's constants name. The source and
  // the blob stay in a directory of `cache` named by their hash, the service's
  // key for the compiled program, so that later processes load it without
  // compiling it again. Compiles the program unless the service holds it, or still
  // compiles it for another process, which may have ended, and loads it, under
  // `limits`.
  Program(std::string_view mil, std::span<const uint8_t> weights, Limits limits,
          const std::filesystem::path &cache = cacheDirectory());
  // Does not throw; an unload whose wait ended stays queued.
  ~Program();
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;

  [[nodiscard]] uint32_t procedure(std::string_view function) const;
  // A procedure's input and output names, each in the order bind() takes their
  // surfaces.
  [[nodiscard]] const std::vector<std::string> &inputs(uint32_t procedure) const;
  [[nodiscard]] const std::vector<std::string> &outputs(uint32_t procedure) const;

  // A procedure over fixed surfaces, which it keeps alive; copies share it.
  class Binding final {
  private:
    struct State;
    explicit Binding(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
    friend class Program;
  };
  // `procedure` over `inputs` and `outputs`, in the order inputs() and
  // outputs() name them. Throws if their counts are not the procedure's.
  [[nodiscard]] Binding bind(uint32_t procedure, std::span<const Surface> inputs,
                             std::span<const Surface> outputs) const;

  // Starts once `event` reaches `wait` and raises it to `signal`, unless the evaluation fails. `done` gets
  // whether it ran, on a thread of the service's or before enqueue() returns; the caller ignores all but the first
  // report, and any for an enqueue() that threw.
  void enqueue(const Binding &binding, const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
               std::function<void(bool)> done);

  // No evaluation may be in flight. The service keeps the compilation.
  void unload(Limits limits);
  // Never compiles: throws, leaving the program unloaded, if the service no longer holds the compilation.
  void load(Limits limits);

private:
  struct Impl;
  // Shared with the work this program queues on the service's queue.
  std::shared_ptr<Impl> impl_;
  Limits limits_;
};

// A line kept beside the compiled programs under `key`; macOS may clear the directory.
[[nodiscard]] std::optional<std::string> recall(std::string_view key) noexcept;
bool remember(std::string_view key, std::string_view line) noexcept;
// Forgets what remember() wrote under `key`.
void forget(std::string_view key) noexcept;

} // namespace splash::ane
