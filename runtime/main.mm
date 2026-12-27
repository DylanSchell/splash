#include "AwakeClock.hpp"
#include "IdleSleepAssertion.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "MediaReader.hpp"
#include "diffusion/Command.hpp"
#include "diffusion/Steps.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"

#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef SPLASH_BUILD_ID
#error "production build requires the generated BuildIdentity.hpp"
#endif

namespace splash {
namespace {

// The dispatch queue only wakes control; the native thread samples the pressure and decides on allocation and reclaim.
class MemoryPressureMonitor final {
public:
  explicit MemoryPressureMonitor(std::function<void()> notify)
      : queue_(dispatch_queue_create("com.splash.memory-pressure",
                                     DISPATCH_QUEUE_SERIAL)) {
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
    if (!source_)
      throw std::runtime_error("unable to create memory-pressure monitor");
    dispatch_source_set_event_handler(source_, ^{ notify(); });
    dispatch_activate(source_);
    timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!timer_) {
      dispatch_source_cancel(source_);
      dispatch_sync(queue_, ^{});
      throw std::runtime_error("unable to create memory-pressure timer");
    }
    // Notifications are coarse, so the control handler also samples host headroom twice a second. An idle engine's
    // write-behind, weight release and trim run on these wake-ups too.
    dispatch_source_set_timer(
        timer_, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
        500 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer_, ^{ notify(); });
    dispatch_activate(timer_);
  }
  ~MemoryPressureMonitor() {
    dispatch_source_cancel(timer_);
    dispatch_source_cancel(source_);
    dispatch_sync(queue_, ^{});
  }
  MemoryPressureMonitor(const MemoryPressureMonitor &) = delete;
  MemoryPressureMonitor &operator=(const MemoryPressureMonitor &) = delete;
  [[nodiscard]] engine::MemoryPressure pressure() const noexcept {
    // Notifications select individual processes and may arrive late, so sample the system level.
    return engine::querySystemMemoryPressure().value_or(engine::MemoryPressure::Normal);
  }

private:
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
};

void printUsage(std::string_view executable) {
  const std::string command(executable);
  writeStderrLine(
      "usage: " + command +
      " serve-native MODEL_DIRECTORY"
      " MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [MAX_CACHE_DISK_BYTES]"
      " [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] [--cached-states int8|exact] [--decode-share SHARE]"
      " [--decode-gap MS] [--gpu-share PERCENT]"
      " [--max-image-patches PATCHES] [--max-video-bytes BYTES] [--persistent-cache KEY_FILE] [--cache-dir DIRECTORY]"
      " [--max-cache-disk-writes BYTES] [--cache-history-spacing TOKENS]"
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off] [--ane-calibration again]"
      " [--activations auto|bf16] [--weights original|auto] [--relaunch-context TOKENS]"
      " [--ple-memory BYTES|auto|off] [--ple-file-cache on|off|auto]"
      " [--expert-memory BYTES|auto|off] [--expert-file-cache on|off] [--route-prior PRIOR]"
      " [--route-protect RANKS] [--sparse-kv-memory BYTES|auto]"
      " [--kv-spill always] [--verify-rows auto|all]"
      " [--max-concurrent-requests REQUESTS] [--loop-adapter DIRECTORY]");
  writeStderrLine("       " + command + " model-check mlx-affine none|safetensors CONFIG [SHARDS] [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " model-check gguf none|gguf CONFIG GGUF_HEADERS [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " vision-check mlx-affine|gguf safetensors|gguf CONFIG ROOT [headers]");
  writeStderrLine("       " + command + " device-check [generate]");
  writeStderrLine("       " + command + " families");
  writeStderrLine("       " + command + " video-frames VIDEO_FILE [SECONDS]");
  writeStderrLine("       " + command + " sound-samples FILE RATE COUNT [counted]");
  writeStderrLine("       " + command + " generate MODEL_DIRECTORY");
  writeStderrLine("       " + command + " steps");
}

// Reports the exception in flight on stderr, as every command ends on one,
// and returns its exit status from sysexits(3): EX_USAGE, after the usage,
// for a command line; EX_DATAERR for a model root it cannot serve, or a video or
// sound it cannot read; EX_IOERR for an I/O failure; else EX_SOFTWARE.
int reportFailure(std::string_view executable) {
  try {
    throw;
  } catch (const engine::UsageError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    printUsage(executable);
    return EX_USAGE;
  } catch (const engine::ModelRootError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  } catch (const media::MediaError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  } catch (const std::system_error &error) {
    writeStderrLine(std::string("error: native runtime I/O failed: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::IoFailure);
  } catch (const std::exception &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::EngineFailure);
  }
}

std::filesystem::path executablePath() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string path(size, '\0');
  if (_NSGetExecutablePath(path.data(), &size) != 0)
    throw std::runtime_error("could not resolve executable path");
  return std::filesystem::canonical(path.c_str());
}

std::filesystem::path metallibPath() { return executablePath().parent_path() / "splash.metallib"; }

// Empty without a home directory.
std::filesystem::path splashCaches() {
  const char *home = std::getenv("HOME");
  return home && *home ? std::filesystem::path(home) / "Library/Caches/Splash"
                       : std::filesystem::path();
}

engine::RuntimeBootstrapConfig
bootstrapConfig(const engine::NativeArguments &arguments) {
  engine::RuntimeBootstrapConfig config{.resources = arguments.resources};
  config.resources.metallibPath = metallibPath();
  config.resources.buildId = SPLASH_BUILD_ID;
  if (const std::filesystem::path caches = splashCaches(); !caches.empty())
    config.resources.defaultCacheRoot = caches / "prefix-cache";
  if (config.resources.cacheRoot.empty())
    config.resources.cacheRoot = config.resources.defaultCacheRoot;
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.scheduling = arguments.scheduling;
  config.nativeLoop.gpuSharePercent = arguments.gpuSharePercent;
  return config;
}

// Writes the newest restore points to disk, then closes the cache; one whose engine fails meanwhile ends uncleanly.
void closePersistentCache(engine::FdTransport &transport,
                          engine::ServingRuntime &runtime) {
  engine::NativeRuntime &loop = runtime.nativeLoop();
  const bool flushed = transport.runFlush(loop, supervision::kFlush);
  if (!loop.engineHealthy()) {
    writeStderrLine("error: the engine failed while it saved its newest restore points (" +
                    loop.engineFailure() + ")");
    return;
  }
  if (!flushed)
    logLine("Persistent cache: stopping before every newest restore point reached the disk.");
  if (!runtime.resources().closePersistentCache())
    writeStderrLine("error: the persistent cache did not reach the disk; the next start takes it "
                    "back on probation.");
}

// Ends a start that failed before Ready: the report on stderr first, then the StartFailed frame,
// so that the server's line follows the report.
int refuseStart(engine::FdTransport &transport, std::string_view executable) {
  const int exit = reportFailure(executable);
  using Kind = protocol::StartFailureKind;
  protocol::StartFailedEvent failure;
  try {
    throw;
  } catch (const engine::UsageError &error) {
    failure = {.kind = Kind::Configuration, .message = error.what()};
  } catch (const engine::ModelRootError &error) {
    failure = {.kind = Kind::Model, .message = error.what()};
  } catch (const engine::RuntimeBootstrapError &error) {
    failure = engine::startFailedEvent(error.report());
  } catch (const std::exception &error) {
    failure = {.kind = Kind::Internal, .message = error.what()};
  }
  const auto frame = protocol::serializeEvent(failure, protocol::ProtocolLimits{});
  if (!frame)
    return exit;
  try {
    transport.outputSink()(*frame.value);
  } catch (...) {
  }
  return exit;
}

// The transport opens before the command line is read, so that every failure before Ready reaches the server.
int serveNative(int argc, char **argv) {
  if (const std::filesystem::path caches = splashCaches(); !caches.empty())
    reportLegacyWeightCache(caches / "weights");
  engine::FdTransport transport(STDIN_FILENO, STDOUT_FILENO);
  engine::StopSignals signals(transport);
  std::optional<MemoryPressureMonitor> pressureMonitor;
  IdleSleepAssertion idleSleep;

  std::unique_ptr<engine::ServingRuntime> runtime;
  try {
    const engine::NativeArguments arguments = engine::parseNativeArguments(argc, argv);
    pressureMonitor.emplace(transport.controlNotifier());
    engine::StartupRetryWindow recovery(supervision::kStartRetryWindow);
    bool reportedRecoveryWait = false;
    while (!runtime) {
      if (transport.shutdownRequested())
        return static_cast<int>(engine::NativeProcessExit::CleanEof);
      engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
      config.resources.memoryPressure = [&] { return pressureMonitor->pressure(); };
      config.resources.cancelled = [&] { return transport.shutdownRequested(); };
      if (arguments.preventIdleSleep)
        config.nativeLoop.holdingRequests = [&](bool held) { idleSleep.hold(held); };
      try {
        runtime = engine::ServingRuntime::start(std::move(config), transport.outputSink(),
                                                [&transport] { return transport.maxTickMilliseconds(); });
      } catch (const engine::RuntimeBootstrapError &error) {
        if (transport.shutdownRequested())
          return static_cast<int>(engine::NativeProcessExit::CleanEof);
        const auto now = AwakeClock::now();
        const auto recoveryDeadline = recovery.retryUntil(error.report(), now);
        if (!recoveryDeadline)
          throw;
        if (!reportedRecoveryWait) {
          logLine("Waiting for sufficient available memory to start; "
                  "the macOS reserve remains protected...");
          reportedRecoveryWait = true;
        }
        const auto resumeAt =
            std::min(now + engine::kStartupMemoryRecoveryPoll, *recoveryDeadline);
        while (AwakeClock::now() < resumeAt &&
               !transport.shutdownRequested()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      }
    }
  } catch (const std::exception &) {
    return refuseStart(transport, argv[0]);
  }
  // The server takes a StartFailed after Ready for a protocol failure, so from here a failure only reports.
  try {
    runtime->announceReady();
  } catch (const std::exception &) {
    // A stop requested meanwhile cuts the Ready write short (FdTransport::writeAll), which is no failure.
    if (transport.shutdownRequested())
      return static_cast<int>(engine::NativeProcessExit::CleanEof);
    throw;
  }

  transport.setControlHandler([&pressureMonitor, &runtime] {
    return runtime->controlPass(pressureMonitor->pressure());
  });
  const auto exit = transport.run(runtime->nativeLoop());
  switch (exit) {
  case engine::NativeProcessExit::CleanEof:
    break;
  case engine::NativeProcessExit::ProtocolFailure:
    writeStderrLine(
        "error: native transport stopped after a protocol failure");
    break;
  case engine::NativeProcessExit::EngineFailure:
    writeStderrLine(
        "error: native transport stopped after an engine failure (" +
        (transport.failure().empty() ? runtime->nativeLoop().engineFailure()
                                     : transport.failure()) +
        ")");
    // A command the backend gave up on may never complete, and teardown would wait for it.
    if (!runtime->resources().backend().healthy()) {
      writeStderrLine(
          "error: the Metal backend is unhealthy; exiting without teardown");
      _exit(static_cast<int>(exit));
    }
    break;
  case engine::NativeProcessExit::IoFailure:
    writeStderrLine(
        "error: native transport stopped after an I/O failure (" +
        transport.failure() + ")");
    break;
  }
  // Not only after CleanEof: a protocol or I/O failure leaves the engine healthy.
  if (runtime->resources().cache().persistent() && runtime->nativeLoop().engineHealthy())
    closePersistentCache(transport, *runtime);
  return static_cast<int>(exit);
}

// The engine's device rule, which the launcher runs before any download:
// serve-native applies it only once the model is prepared. With `generate`,
// also what that command expects of the GPU, which the installer checks before
// it downloads a model for it (install/diffusion.py).
int checkDevice(int argc, char **argv) {
  const bool generate = argc == 3 && std::string_view(argv[2]) == "generate";
  if (argc != 2 && !generate)
    throw engine::UsageError("device-check takes no arguments, or generate");
  if (const auto message = metal::probeDeviceCapabilities().validationMessage())
    throw std::runtime_error(*message);
  if (generate) diffusion::requireGenerateDevice(metallibPath());
  return 0;
}

// The rules for an upstream model's configuration, which the installer runs before any weight download:
// prints the family as JSON, or refuses.
int checkModel(int argc, char **argv) {
  // The draft's config follows the target's config and headers directory, which a GGUF always has.
  const bool headers = argc > 2 && (std::string_view(argv[2]) == "gguf" ||
                                    (argc > 5 && std::filesystem::is_directory(argv[5])));
  const int draftIndex = headers ? 6 : 5;
  if (argc != draftIndex && argc != draftIndex + 1)
    throw engine::UsageError(
        "model-check takes the source formats, the target's config, the target's headers and the draft's config");
  const auto path = [&](int index) {
    return index < argc ? std::optional<std::filesystem::path>(argv[index]) : std::nullopt;
  };
  std::optional<model::gguf::WeightModes> weights;
  const std::string_view family = model::inspectSourceConfiguration(
      argv[2], argv[3], argv[4], draftIndex == 6 ? path(5) : std::nullopt, path(draftIndex), &weights);
  // The last three are absent without the checkpoint's headers; memory_budget_bytes is the automatic budget.
  json::Writer w;
  w.object([&] {
    w.field("family", family);
    w.array("vision_prefixes", [&] {
      for (const std::string_view prefix : model::visionTensorPrefixes()) w.value(prefix);
    });
    if (weights) {
      w.field("quantizable_weights", weights->differ);
      w.key("weight_bytes");
      w.object([&] {
        w.field("original", weights->originalBytes);
        w.field("auto", weights->autoBytes);
      });
      const DeviceCapabilities device = metal::probeDeviceCapabilities();
      w.field("memory_budget_bytes", engine::EngineMemoryPolicy::hardBudgetBytes(
                                         device.recommendedMaxWorkingSetBytes, 0, device.physicalMemoryBytes));
    }
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// Checks the tower in ROOT/vision, bound to its headers alone with `headers`, else prepared from the downloaded files.
int checkVision(int argc, char **argv) {
  const bool headers = argc == 7 && std::string_view(argv[6]) == "headers";
  if (argc != 6 && !headers)
    throw engine::UsageError("vision-check takes the source formats, the target's config, the tower's root and, "
                             "for its headers alone, headers");
  model::checkVisionSource(argv[2], argv[3], argv[4], argv[5],
                           headers ? model::SourceContents::Headers : model::SourceContents::Files);
  return 0;
}

// Prints model::familyFacts as JSON by family, for install/families.py.
int printFamilies(int argc) {
  if (argc != 2)
    throw engine::UsageError("families takes no arguments");
  json::Writer w;
  w.object([&] {
    for (const model::FamilyFacts &facts : model::familyFacts())
      w.object(json::Key(facts.family), [&] {
        w.field("experts", facts.experts)
            .field("recurrent_state", facts.recurrentState)
            .field("streamed_table", facts.streamedTable)
            .field("sparse_kv", facts.sparseKv)
            .field("dense_ffn", facts.denseFfn)
            .field("context_tokens", facts.contextTokens)
            .field("max_context_tokens", facts.maximumContextTokens)
            .field("activations", facts.activations)
            .array("kv_formats", [&] {
              for (const kv::FormatFacts &format : kv::kFormatFacts)
                if (facts.kvFormats & kv::formatBit(format.format)) w.value(format.name);
            });
      });
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// The frame indices of `line`, separated by spaces, as video-frames reads
// them: ascending, a frame repeated as wanted, each below the video's
// `frames`.
std::vector<uint64_t> frameIndices(std::string_view line, uint64_t frames) {
  std::vector<uint64_t> indices;
  for (const char *at = line.data(), *end = at + line.size(); at < end;) {
    if (*at == ' ') {
      ++at;
      continue;
    }
    uint64_t index = 0;
    const auto [stop, error] = std::from_chars(at, end, index);
    if (error != std::errc() || index >= frames || (!indices.empty() && index < indices.back()))
      throw engine::UsageError("video-frames reads ascending frame indices below the video's frame count");
    indices.push_back(index);
    at = stop;
  }
  return indices;
}

// A whole number of a command line.
uint64_t wholeNumber(std::string_view text) {
  uint64_t number = 0;
  const auto [stop, error] = std::from_chars(text.data(), text.data() + text.size(), number);
  if (error != std::errc() || stop != text.data() + text.size())
    throw engine::UsageError(std::string(text) + " is no whole number");
  return number;
}

// The frames of a video file a client sent, which the server runs sandboxed
// (server/video_worker.py), as it samples them: first one JSON line of the
// video's frame count and rate (media::probe), then, for the frame indices the
// line on stdin names (frameIndices), each frame (media::decode) as its upright
// width and height (two little-endian uint32) and its RGB rows; the server times
// a frame by its index, as the reference does. With SECONDS, for a generation,
// the line gives the times of the frames that lie before that too (media::Track),
// and the frames are as macOS shows them. Everything goes through stdout's
// stream, flushed after the line and after each frame, which the server reads as
// it comes. A file it cannot take as a video ends it with EX_DATAERR and the
// reason on stderr.
int videoFrames(int argc, char **argv) {
  if (argc != 3 && argc != 4)
    throw engine::UsageError("video-frames takes a video file and how much of it to time");
  const std::filesystem::path path(argv[2]);
  const uint64_t seconds = argc == 4 ? wholeNumber(argv[3]) : 0;
  const media::Track track = media::probe(path);
  json::Writer w;
  w.object([&] {
    w.field("frames", track.frames);
    w.key("fps").exact(track.fps);
    if (seconds)
      w.array("times", [&] {
        for (const double time : track.times)
          if (time < static_cast<double>(seconds))
            w.exact(time);
      });
  });
  std::printf("%s\n", w.str().c_str());
  if (std::fflush(stdout) != 0)
    throw std::system_error(errno, std::generic_category(), "cannot write the video's track");
  std::string line;
  std::getline(std::cin, line);
  const std::vector<uint64_t> indices = frameIndices(line, track.frames);
  media::decode(path, indices, [](const media::Frame &frame) {
    const uint32_t sides[2] = {frame.width, frame.height};
    if (std::fwrite(sides, sizeof sides, 1, stdout) != 1 ||
        std::fwrite(frame.rgb.data(), 1, frame.rgb.size(), stdout) != frame.rgb.size() || std::fflush(stdout) != 0)
      throw std::system_error(errno, std::generic_category(), "cannot write a video frame");
  }, seconds != 0);
  return 0;
}

// The sound of a file `splash generate` is given (server/references.py): one
// JSON line of how many samples were read, at RATE a second, which `counted` is
// all it has, then the first COUNT of them, left and right in turn, in fp32
// (media::sound). A file it cannot read ends it with EX_DATAERR and the reason
// on stderr.
int soundSamples(int argc, char **argv) {
  const bool counted = argc == 6 && std::string_view(argv[5]) == "counted";
  if (argc != 5 && !counted)
    throw engine::UsageError(
        "sound-samples takes a file, the samples of a second, how many to give and whether all are counted");
  const media::Sound sound =
      media::sound(argv[2], static_cast<uint32_t>(wholeNumber(argv[3])), wholeNumber(argv[4]), counted);
  json::Writer w;
  w.object([&] { w.field("samples", sound.length); });
  std::printf("%s\n", w.str().c_str());
  if (std::fwrite(sound.samples.data(), sizeof(float), sound.samples.size(), stdout) != sound.samples.size() ||
      std::fflush(stdout) != 0)
    throw std::system_error(errno, std::generic_category(), "cannot write the sound");
  return 0;
}

// One picture or video (diffusion/Command.hpp).
int generate(int argc, char **argv) {
  if (argc != 3)
    throw engine::UsageError("generate takes a model directory");
  return diffusion::runGenerateCommand(metallibPath(), argv[2]);
}

// A denoiser's steps for another program (diffusion/Steps.hpp).
int steps(int argc) {
  if (argc != 2) throw engine::UsageError("steps takes no arguments");
  return diffusion::runStepsCommand(metallibPath(), std::string(SPLASH_BUILD_ID).substr(0, 16));
}

} // namespace
} // namespace splash

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const std::string_view command = argc > 1 ? argv[1] : "";
      if (command == "device-check")
        return splash::checkDevice(argc, argv);
      if (command == "model-check")
        return splash::checkModel(argc, argv);
      if (command == "vision-check")
        return splash::checkVision(argc, argv);
      if (command == "families")
        return splash::printFamilies(argc);
      if (command == "serve-native")
        return splash::serveNative(argc, argv);
      if (command == "video-frames")
        return splash::videoFrames(argc, argv);
      if (command == "sound-samples")
        return splash::soundSamples(argc, argv);
      if (command == "generate")
        return splash::generate(argc, argv);
      if (command == "steps")
        return splash::steps(argc);
      throw splash::engine::UsageError(command.empty() ? std::string("expected a command")
                                                       : "unknown command " + std::string(command));
    } catch (const std::exception &) {
      return splash::reportFailure(argc > 0 ? argv[0] : "splash");
    }
  }
}
