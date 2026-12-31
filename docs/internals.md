# Internals

[The tour](tour.md) follows one request and one start through the code and
explains its words. This page is for someone who changes the engine: the shape
of each part, the rules that hold between parts, and the reasons for choices
that look odd.

## Code and API boundaries

The code has five layers, each depending only on those below it ([engineering
rules](../CONTRIBUTING.md#engineering-rules)), and `make architecture-check`
holds them to it:

- `server/`, `install/`, `app/` and `comfyui/`: the HTTP APIs, chat templates and
  streaming; the launcher and the installation of models; the desktop app; the
  [nodes for ComfyUI](comfyui.md), which run in ComfyUI's own Python and reach the
  engine by the messages of [`splash steps`](steps.md) alone. They reach the
  engine through the wire protocol alone, and nothing in the server branches on
  a client's name or version.
- `runtime/engine/`: scheduling, memory admission, the prefix cache and the wire
  protocol.
- `runtime/diffusion/`: [image and video generation](#image-and-video-generation),
  beside the engine and without it.
- `runtime/model/`: the target, the draft, the vision towers and the loading of
  their weights.
- `runtime/ops/`: the operators and the choice of their kernels. `runtime/ane/`
  is the Neural Engine's client, on the private AppleNeuralEngine framework.
- `runtime/metal/`: the Metal backend, the kernels and their ABI.

`dev/` holds the tests, the benchmarks and the build and release tools.

In `server/`, `server.py` owns HTTP and startup, and one table, `ROUTES`, names
each endpoint's handler and error shape. Each API has one module in `dialects/`,
which holds its whole contract: how its requests become Chat requests, its
complete and its streamed answers, and its errors. No dialect imports another;
what they share lies beside them. One parser (`output.py`) reads generated text
for streamed and complete answers alike, so the two differ only where a streamed
call cannot be taken back ([tool calls](api.md#tool-calls)). A module imports
the others of its package relatively, and those that also run as scripts, such
as `install/launcher.py`, do so through a PEP 366 header. `serve_options.py`
defines once each option that `splash serve` and the server share. It imports
only the standard library, as the launcher parses the options before `.venv`
exists.

What the engine holds constant (the Metal command timeout, the latency window,
the checkpoint interval and the like), its clocks and its measurement of free
memory are parameters of the component that uses them: production keeps the
defaults, and tests set them. Durations are measured on `AwakeClock`, which
stops while the Mac sleeps; the standard library's steady clock and timed waits
count sleep, so `make architecture-check` refuses them.

## Installation

`install/upstream.py` installs a model from its Hub repository, and
`install/local.py` from files on disk. The result of both is an assembly: a
directory of links to the source files and to the metadata derived from a GGUF,
named by the digest of its record and never changed once published.
`assembly.py` lists what one holds. The other modules own one part each:
`hub.py` the Hub cache, its pins and downloads, `delta.py` the tensors a new
commit changed, `families.py` each family's draft, `generation_models.py` the
models of [`splash generate`](generate.md), each a fixed set of files, and
`diffusion.py` their installation, `comfyui.py` which ComfyUI `splash comfyui`
opens and `comfyui_models.py` the files that a workflow lacks, and `models.py`
the selections, the installation lock and the command line. The installer asks the
engine whether it can serve a model, so a checkout builds the engine before it
installs.

The assembly's `model.json` records the sources at their commits and each file's
path, size, modification time and digest. Every start checks all but the
digests. A selection link in the models root names the assembly that a model ID
and its options serve. A server holds a lock on its assembly while it runs; an
assembly that no selection links and no server holds is collected.

These rules keep installations safe from each other and from the Hub cache's own
tools:

- An installation resolves each source to a commit once and downloads by that
  commit, so an update of the repository cannot mix two revisions.
- It publishes atomically. If anything fails before that, the installed assembly
  starts.
- It pins its snapshots in the Hub cache (`refs/splash/<owner>/<commit>`), so
  that `hf cache prune` keeps them. The owner is a digest of the selection
  link's path, or of the assembly's while a server still holds a replaced one.
- `~/Library/Application Support/Splash/pin-owners` records each owner's link
  and its volume's UUID, for all models roots of the account. By it a removal
  tells a pin whose installation is gone, which it drops, from one on a disk
  that is not mounted, which it keeps.
- A removal or an update frees only files that no assembly of any known models
  root links. While one root or record cannot be read, no file of the Hub cache
  goes. An update also leaves whole a snapshot into which another tool has
  downloaded.
- While an installation downloads, an entry beside the assemblies, held as a
  server's is, names the files it is going to link, such as a draft that the
  cache has, so that a removal leaves them.
- Selection links are relative, and assemblies and metadata are known by their
  names, so the models root can be renamed or mounted elsewhere. A GGUF's
  assembly links its metadata by an absolute path, so it is built again at its
  next start there, without a download.

A start with a LoRA adapter or a local draft makes a second assembly from the
installed one, under a selection named `components-<assembly>`. It goes once no
installation uses the assembly it was made from. A removal of several
installations with `--with` takes them together, or none where one is refused,
as the app deletes a generation model with the adapters of its steps.

### Which commit a start takes

`hub.Repository.resolve` alone decides whether a start asks the Hub
([revisions](server.md#revisions)):

- If the commit is the installed one, the assembly's files are checked and the
  model starts. It is assembled again first, from the snapshots it links, if its
  draft's repository moved or this release derives the GGUF metadata otherwise,
  and from the Hub's listing if it serves text only and this release reads
  towers of its family that the last attempt did not.
- If the commit is new, only what changed is downloaded: whole files, or single
  tensors of a GGUF or safetensors file that another cached commit holds.
- If the Hub does not answer, or the new commit cannot be installed, the
  installed assembly starts and a line gives the reason.
- With `--offline` an installed model starts without a request. With a 40-hex
  `--revision` it does too, unless it may still lack its tower.

A missing or damaged assembly is built again. Without the Hub it is built from
the cached snapshot of the commit that the installation or the Hub cache records
for the revision. Downloads by commit record no branch, so Splash writes
`refs/main` itself, once the files are there: a snapshot folder alone does not
show that a download finished. `install/cached.py` uses the same path to
install, for the app, every model the Hub cache already holds whole.

### Downloads

Over Xet, `hub._fetch` has huggingface_hub fetch one file at a time, as four at
once can make the Hub answer 429. Where Xet fails or crawls (`hub._XetWatch`),
the partial files are removed and the rest of the process downloads over HTTPS,
except for files over 50 GB, which only Xet brings.

huggingface_hub's own threads finish their files before they let an interrupt
through. The download therefore runs on a thread that the installer can abandon
(`hub._interruptible`), so that Ctrl+C or SIGTERM ends it at once. The partial
files this leaves are removed by the repository's next download or the app's
next launch.

The app and the launcher read the installer's results as JSON lines on stdout:
`download` with the bytes done and the total, `prepared` with an outcome,
`component` with the path of a fetched LoRA or draft, `removed` with the bytes
freed, and `error` with a kind, which the app words, and a message. This is an
interface between Splash's own programs, not a public one.

A launcher that runs without writing bytecode passes this on to everything it
starts, as bytecode inside a signed app would break its signature. A packaged
launcher also sets `PYTHONNOUSERSITE=1` for the server, since the bundled Python
would read the user's packages ahead of its own; the agents it launches do not
inherit that.

## Weight loading

Every start writes a model's tensors from their source files into weight images:
Metal buffers, one for each layer and others for the token table, the head, the
draft and the vision tower, laid out as the kernels read them. No copy of a
prepared model stays on disk. Target and draft images hold their weights as the
block planes of the GGUF kernels (`MDGG0001`) whatever the source was, so there
is one set of kernels for all sources. A vision tower keeps the BF16 layout of
its encoder, with the projections its source quantizes as such planes.

A source has a loader, which checks its metadata and plans the images, and a
writer, which writes them:

| Source | Loader | Planned by |
| --- | --- | --- |
| GGUF target | `GgufTargetLoader` | `GgufImage.cpp` |
| safetensors target | `SafetensorsTargetLoader` | `SafetensorsImage.cpp` |
| draft | `DraftCheckpointLoader` | `DraftCheckpoint.cpp` |
| vision tower | `VisionLoader` | `VisionLoader.cpp` |

`GgufPreparation` writes the first three and `VisionPreparation` the last. All
loaders run before the first image is written, so a bad file fails the start
early. A family whose layer images are not one for each layer, such as Inkling
2, whose steps run its 24 weight layers twice, plans through its own
`ggufTargetPlan`. [Models](models.md) gives the formats that load and what each
becomes.

### What loading may round

Loading keeps the source's values. These are the exceptions, and a new one needs
a reason as good:

- `--weights auto` loads 16-bit projections, experts and heads as Q8_0. The
  default, `original`, keeps them. Under both, 16-bit experts that MXFP8 holds
  exactly load as MXFP8, and F32 rows that BF16 holds exactly as BF16.
  `gguf::weightForm` is the one rule for all of this.
- Values that a kernel reads unquantized (GDN alpha and beta of two formats, a
  quantized shared-expert gate) are decoded to F32 as GGML decodes them.
- Some values are computed and rounded once: the GDN decay of a safetensors
  target, norm weights stored as `w` for a norm that multiplies by `1 + w`, Muse
  Glimmer's final norm, which takes in the logits' multiplier, and an expert's
  global scale.
- MLX's F16 scales and biases become the nearest BF16, as do the entries of a
  quantized position table. Muse Glimmer's packed token table rounds the minimum
  of each group to a Q4_K block's.
- The draft's BF16 projections are quantized to 4 bits in groups of 64, as MLX
  does.

Any other tensor that a kernel reads as BF16 must be exactly representable in
it; otherwise loading fails and names the tensor. The hashes in
`dev/tests/fixtures/weight-goldens/` fail the tests when a byte of an image
changes; the README beside them says how to update them.

### Writing the images

A writer writes every byte of its image, padding included, as a new buffer's
contents are undefined. Memory during a load is the images plus a little
staging: 4 MiB a thread, and two buffers of 32 MiB, one of which the GPU repacks
into planes (`gguf_repack`) while the next chunk is read into the other. Sources
are read uncached (`F_NOCACHE`), so that the page cache keeps no second copy of
the model, and in whole pages, because an uncached read that starts inside a
page goes through the cache after all. After each image the writer checks that
no source was written since it was opened, so a file replaced in place fails the
load instead of mixing two versions.

An image's record names what it was written from by the digest of the assembly's
`model.json`. The fingerprints in `/status` cover it, and so models of the same
layout from different sources never share one.

### Planning before the load

The memory plan needs the formats of the weights, which decide the sizes of the
arenas, before any weight is loaded. `model::plannedTarget` gets them by running
the same loader and readers over images that only reserve their size and hold
the bytes their readers parse. The start then refuses, before it reads the
weights, a model that cannot fit the budget with one lane, and a `--max-context`
that the plan cannot hold. Where weights stream or KV goes to the SSD, the
context is only checked after the load, as it depends on the size of the stores.

### Idle release and restore

After `--idle-release` without a request, the engine frees the images, the step
scratch (the arenas, which hold nothing between requests), the expert store and
the Neural Engine program. Views of released memory stay valid handles, and a
command that uses one fails. The engine gives back the prefix cache too, after
writing it to the SSD cache where that takes writes ([memory
rules](#memory-rules)).

The next request waits while `ReleasableMemory` restores all of it in that
order:

- The engine takes back one image a tick and writes it on another thread, so the
  loop keeps answering. This matters because the server stops an engine that is
  silent for 30 s, and one image can be 28.8 GB. While an image is written,
  which may use the backend, the engine only ends requests at their deadlines.
- The images' memory is admitted as memory that waiting requests need, so
  neither the host's margins nor macOS's warning refuses it. Critical pressure
  does.
- A refused image is tried again every tick. Each request waits for it on its
  own clock and fails with `resource_timeout` after 30 s without progress. Once
  no request waits, a refusal ends the restore and frees what it wrote.
- The expert store comes back after the scratch, and at its floor, so that its
  growth never takes memory that every step needs.
- Any other failure, such as a source that changed, stops the engine, and the
  server starts it again.

### Explicit weights release

`POST /v1/memory/release` runs the same release at once, whatever
`--idle-release` says, for a Mac shared with other memory-heavy work. The server
sends a `ReleaseRequest` frame. The engine releases if it holds no request and
restores nothing, and answers with its status either way; from
`weights.released` and `weights.restoring` the server chooses between `200` and
`409 engine_busy`. The [API](api.md#endpoints) lists the answers.

### Targets

Every family's target is a `QwenTarget`: a class that holds the blocks the
families share (the checks and plans of a step, the GDN and attention mixers,
dense and MoE FFNs, the draft's captures, the head). `Qwen3_5Target`, which also
runs Flint, `Qwen4ExpTarget`, `NemoChonkTarget`, `Inkling2LoopTarget` and
`MuseGlimmerTarget` compose them into a layer loop. What a family changes in a
shared block is a value of its layout (`QwenTargetDimensions`), which the block
reads; blocks do not branch on the family. Sliding windows, layers without RoPE,
attention sinks, the router and the shared expert's slices are such values.

A new size of an architecture is one more value in `model::kFamilies`, with its
draft in `FAMILIES` (`install/families.py`). A GDN or attention shape that no
family had also needs its kernel instances and a row among the compiled shapes in
`ops/GDN.cpp` or `ops/PagedAttention.cpp`. The kernel tests take every family's
shapes from that list.

The weights of every source reach the operators in the same types (`Projection`,
`BlockMoeWeights`, `EmbeddingWeights`), read by `BlockTargetFormat`. The one
trace of the container left is the order of the value heads in the GDN's output
projection: llama.cpp's tiled or MLX's grouped.

Inkling 2 is the family that shares least. Its layout lists the 48 layers that
its steps run, each a layer application with a weight layer, and its target runs
operators of its own:

- `ops::BlockResidualMix` mixes the states of earlier applications. A
  threadgroup takes a row and a thread four columns, so that a state is read
  once for the row's three passes. The mix leaves the message gates only
  coefficients, and they mix the messages again from the states: the messages
  themselves, in fp32, would be four times the states' bytes.
- `ops::MessageGate` picks its kernels and splits by the gated rows of the whole
  step, so a lane's gates may add their sums in another order when lanes join
  its step.
- A decode step runs a convolution inside the dispatch that makes its input (the
  MoE combine, the FFN mix), which saves a dispatch a layer. The bits are those
  of the two dispatches run apart, which a prompt chunk still runs.

Its draft reads each row as the draft's producer captured it
(`DraftReads::LayerInputs`): the target captures, at an id the draft reads, the
rows passed into that application, its block residual's partial sum before it, and
at id 48 the rows that the head reads.

## Kernels

A tensor keeps the format it was loaded in, and the kernels decode it as they
multiply. Norms, the GDN's decay, alpha and beta, and the gate of the shared
expert run in fp32, as in llama.cpp. So does the MoE router, whatever format its
checkpoint holds it in: its scores pick the experts, so it stays off the block
tiles, which round weights to half.

### How a command runs

A prompt chunk and a decode step run through the same layer loop
(`QwenTarget::addPrefill`) and the same operators. A decode step passes the
chunk its own buffers (`QwenTargetDecodeBuffers`), and its lanes take the place
of the chunk's sequences. It differs where the work does: its GDN layers advance
each lane along a tree of rows, the head runs over every row, and it takes no
share of the Neural Engine.

The host fixes how many rows a decode step holds before it encodes it, by the
measured cost of steps and each lane's chances ([the rows of a
step](#the-rows-of-a-step)). Which rows these are, and how many each lane gets,
only the draft's selector knows, on the GPU. It writes a layout, a
`SplashLaneRows` for each lane, and every operator that works by lane reads that.
On the host a lane has only a cap, 8 or 16 rows, which sizes grids and scratch.
Rows that belong to no lane are computed by the projections but never selected,
attended, routed or retained.

A lane's rows form a tree (`metal/abi/VerifyTree.h`): the anchor, and proposals
that each follow a parent. A row takes the position of the anchor plus its
depth, and attends the history and its own ancestors. K/V and the GDN's tape are
written at the row's place in the block, so siblings never collide. Once rows
are accepted, `PagedAttention::addPathCommit` moves the path's K/V to the slots
of their depths, and the lane's next step folds the path from the tape into the
GDN state. A state therefore has two cells, one that a step reads and one that
it writes, each with a tape.

In a prompt's last layer only the last row of each sequence is read, so only
those rows go on past its attention (`QwenTarget::planOutputRows`). Every row
still writes its K/V. A MoE target's read rows then share their experts with
fewer rows than in a whole chunk, and so differ from a whole chunk's by rounding
(a KL of about 1e-8, at most 7e-6 on Qwen4-35B-A3B). Mistral 5's draft reads the last
layer, so there this holds in the chunks from which it captures no row, whose rows before
the last only advance the state of the layer's delta product.

### Which bits may change

These rules say when a row's result may depend on what runs beside it. A change
to a kernel or a plan must keep them.

- On one tile with one split, a row's bits never depend on the other rows.
  Kernels that share work between rows or projections (fused projections, gate
  and up in one pass, chained expert passes, shared stages, any order of walking
  a grid) write the bits of the work done apart.
- The tile and its splits follow the rows of the command, and each adds its
  products in its own order. So a greedy answer can change with the requests
  batched beside it.
- An expert's tile of one or two rows sums in another order than a fuller one.
  So a MoE row also depends on how many rows of the step share its expert.
- Under `--verify-rows auto` the number of rows follows costs measured on this
  Mac and what earlier requests accepted, so two runs of one request can differ.
  `--verify-rows all` removes that, and comparisons between builds must use it.
- A value that is not finite makes only its own row's result not finite, so that
  a broken lane fails alone. INT8 codes would hide it; their scale becomes NaN
  instead.

### Tests of the kernels

The Metal tests run under shader validation (`MTL_SHADER_VALIDATION=1`), which
checks each access against its buffer. It also changes the code: on macOS 27 it
loses values that a lane holds in registers or in arrays of its own, so sums
come out zero or a whole row group wrong. No released kernel does this without
validation. Some kernels therefore have shapes that only validation asks for,
each noted where it is, and a few results are judged in a plain run alone: tiles
that `test::validationKeeps` leaves out, and the attention of a prompt chunk's
pairs of rows. When a validated test fails, run it alone and then without
validation; a failure that only validation shows changes no arithmetic. One of
these shapes is a rule for new kernels: nothing that takes the running sums of a
`matmul2d` may stay a function call. A trial kernel that stored its sums through
a call lost them on M5 GPUs even in plain runs.

Bit equality is checked without validation (the `bitwise` sections that
`make test-engine-metal` runs). It holds for the compiler and GPUs that were
tested, and is no guarantee for others.

### The GDN scan

A prompt's scan carries an fp32 state of 128 x 128 for each value head through
the rows. Row by row this is four passes over the state for each row. A run of
at least 32 rows, and at least one for each GPU core, scans in blocks of 16
instead (`metal/abi/GDN.h`): one matrix product gives what all rows of the block
read of the state before it, small coefficients solve what they read of each
other, and a second product adds their updates. Apple10 and Apple11 run the
products on the neural accelerators, with each fp32 operand as two halves;
Apple9 runs them on the ALUs. A block starts again after each state that is
captured inside a chunk, so where states are captured changes the rounding.

A query and a key are divided by the root of their squares' sum plus 1e-6, and
the decay is `exp(-A softplus(a + dt))` in fp32, as in the publisher's code. The
normed queries and keys count in fp32 too, though the products read bf16: each
is a row of bf16 values times one number, so the kernels multiply the row, scaled
by a power of two, which rounds nothing, and take the rest of the number together
with the token's decay and write gate (`GdnLength`).

The two scans round differently. The scan in blocks drifts less where a decay is
just under one. On the other hand, a value that a block writes over stays in the
state to about 2^-24 of its size until the next block. `gdn-metal` holds the
block scan to the row scan's error and to bounds for this.

A decode step reads the state before its block and carries each row's query up
its path, so it stores no state for each row. Only chains of up to four rows
advance the state row by row.

### Kernel selection

Three pieces choose every kernel, and nothing in the engine or the models
branches on the GPU:

- `DeviceCapabilities` names the device's class and its cores. Apple9 is M3 and
  M4, Apple10 is M5, and Apple11 is M6. From Apple10 on each core has a neural
  accelerator.
- `KernelCalibration` holds every measured constant as data, a row for each
  class and sometimes for a range of cores, with the reason beside it.
- `KernelSelection` holds one rule for each family of operators over that row.
  `Linear` and `ExecutionPlans` plan through them.

A class also says which elements of a `matmul2d` each SIMD lane holds
(`MatmulLanes`). Most tiles rely on this, although Apple calls the layout
implementation defined and no start checks it. A macOS that changed it would
give wrong answers without an error, so run `make test-engine-metal` first on
every new macOS and GPU family.

One setting joins the measured row: whether activations may be rounded to int8
(`Int8Activations`, from `--activations`). A family sets its default in its
layout. The setting also holds the residual streams of hyper-connected targets
in bf16 rather than fp32, where the GPU has int8 prefill at all.

`kernel-selection` compares every plan of every family on nineteen devices with
a golden file, as one hash for each group of plans. After a change of a rule,
the groups that differ show what it touched, and `--dump DIR` writes the plans
in full.

#### Projections

| Rows of the command | Apple10, Apple11 | Apple9 |
| --- | --- | --- |
| 1 or 2 | column tile | column tile |
| 3 to 32 | matrix tile | register tile; staged tile for F16 and formats decoded by lookups |
| 33 to 192 | prefill tile if its row groups fill the GPU, else matrix tile | staged tile; prefill tile where it stores no more rows |
| more | the same | prefill tile |
| more than 64 of a prompt, with int8 activations | [int8 prefill tile](#int8-activation-prefill) for the formats it takes | never |

A projection takes the int8 tile only if every segment's format does, except by segment
(`Projection::int8BySegment`: Mistral 5's attention), where past 128 rows the others run the
bf16 tile. One whose publisher keeps its inputs in bf16 never does (`Projection::bf16Inputs`:
Mistral 5's delta products and the projections around its experts).

Two groups of formats go their own way: rotated PQ2_0 ([rotated
projections](#rotated-projections)) and [oQh](#oqh-tiles). A family trained with
int8 inputs (Muse Glimmer, `QwenTargetDimensions::int8EveryStep`) rounds in
every step, decode included. Apart from these, a decode step rounds nothing
here, whatever its rows, so that no request's answer is rounded because others
share its step. A draft's own layers stay in bf16.

#### Attention

Dense attention runs a sequence's rows in tiles or, on Apple10 and Apple11, a
prompt's in parts of 32 rows ([target attention](#target-attention)). Each tile
or part divides the history among splits, whose partial sums a reduce combines.
The number of splits comes from costs fitted on each class
(`AttentionPlanning.hpp`): enough to fill the threadgroups that the GPU keeps
resident, without a short last wave. A prompt's sequences in tiles choose as if
each ran alone. A decode step's lanes share the GPU, and the host does not know
their rows, so the device chooses (`PagedAttention::addStepSplits`): against
splits that each lane chose alone this took 15 to 34% off a layer. A lane's sums
therefore follow its step's lanes.

Histories longer than the GPU's caches are read in passes of `chunkPassBytes`,
so that all parts read a stretch while it is cached. INT8 pages are scored with
INT8 queries once a split reads enough pages to repay their quantization, one
choice for the whole command, and never on Apple9.

A vision tower's attention runs in dispatches of as many heads as have their
threadgroups on the GPU at once (`kWaveThreadgroups` in `DenseAttention.cpp`): those
read the same keys and values together, where a later wave's would read others. On
Apple11 a projection whose weights outgrow what the caches keep from one tile of rows
to the next is split into ones that fit (`DenseTileCalibration`), to the same bits.

### Warmup and pipelines

Metal compiles a kernel's pipeline when a command first names it, while the
serving loop waits. That takes milliseconds with a warm shader cache and seconds
with a cold one, after an install or an update of macOS. So before Ready the
start creates the pipelines of every command that serving runs, and it runs only
one command of each kind (`ServingRuntime::requireWarmup`):

- Prefill: one chunk of the most rows, and one of the fewest rows of each class
  of chunks that has kernels of its own (`ExecutionPlans::prefillRowClasses`).
  Only the first runs, and of it only the first layers, unless the Neural
  Engine's set-up needs the time of all.
- Decode: one cycle of one lane, and of each lane count whose step costs the
  start measures. The other widths only create their pipelines.
- The restore of a cached state, where memory holds one beside a lane.
- The variants that depend on the history, for the longest history the model
  serves, without running them.

A new choice of kernel by rows must be covered here. Either it has one
threshold, which the smallest and the largest chunk straddle, or it adds a class
to `prefillRowClasses` or `decodeRowClasses`, or its operator names the other
kernel to the graph (`CommandGraph::alternate`). `kernel-selection` checks this
for all chunks on all its devices. What a class misses compiles while a request
waits; the log names each such pipeline, and
`metal.pipelines_created_while_serving` counts them.

A command's new pipelines compile together, at most four at once, as each
compilation holds memory of its own. The start reports its warm-up in steps,
which the console and the app show. The first start after an update can take
minutes: 145 s for Flint on an M5 Pro, where later ones take 14 s.

### GGUF tiles

These tiles of `LinearTile` run every quantized projection:

- The column tile computes one column a lane in registers, for one or two rows.
- The matrix tile multiplies fragments of 16 rows with `matmul2d` and decodes
  the weights into registers, with no barrier in its walk of the inputs. A plan
  costs the fragments that its rows fill.
- The register tile feeds the codes themselves to 8 x 8 matrix operations, over
  a table of the activations. The kernel that produces the input writes this
  table beside its rows (`_table16` in the kernel names).
- The staged tile decodes weights into threadgroup memory. Its int8 form runs
  rotated PQ2_0 on Apple10.
- The prefill tile does the same for groups of 48 rows, so a weight is decoded
  once for all of them. Where a format of 8 bits or more asks for more than the
  memory delivers, 128 rows share one stage. Up to 128 rows, one dispatch runs
  the segments of up to three formats, which leaves fewer cores idle. A longer
  chunk runs one dispatch a format: macOS 27.3 compiles the kernel of several to
  code that takes 12 to 28% longer on an M6.

Except for the bf16 prefill tile, a tile may split the inputs of a projection
among threadgroups when its grid would leave cores idle. The last partition to
finish adds the partial sums (`kernels/common/split_reduce.h`). Every thread
fences before its threadgroup counts itself as arrived, and again before it
reads: a barrier orders memory for its own threadgroup alone.

A projection may hold several tensors (`QuantizedSegment`), each in its own
format. They run in one dispatch where the tile allows it, as a dispatch costs
about 0.045 ms however little it does. A pipeline compiles only the formats that
its projections use, given as function constants.

A head of 8-bit codes is stored in split planes where decode steps run the
matrix tile: the leading 5 bits of all codes, then the last 3. When a step needs
only its greatest logits (greedy or top-k, no mask, no penalty),
`Linear::addRankedHead` reads the leading bits first. The norm of the missing
bits times the norm of the input bounds how far each logit can be off, so only
tiles that could still reach the ranks read whole codes. Every logit at or above
the last floor is the exact one, and the sampler counts none below it. Starts of
many lanes keep the head whole, since past 32 rows the split planes take longer.

`metal/abi/QuantFormat.h` lists the formats and `kernels/common/quant_formats.h`
decodes them. The tables and the decoding follow llama.cpp, whose notice
`THIRD_PARTY_NOTICES` keeps.

#### Experts

Each row routes to the top experts of its router, and also to the slices of the
shared expert, which run as experts of the same width
(`ops::kCompiledMoeRoutings`). A grouping kernel sorts a step's routes by expert
into tiles and writes the grid of the two expert passes, gate/up and down, which
are dispatched indirectly. The passes find an expert through the block's slot
table, in the weights' image or, where experts stream, in the chunks of the
[expert store](server.md#streamed-experts). A streamed block's passes run over the
experts in memory beside the load of the others, then over those it brought.

Mistral 5's routed experts read the streams from before the layer's mixer. So a
decode step runs two chains side by side (`CommandGraph::pair`): the routing and the
experts, and the mixer with the shared expert. The GPU starts a dispatch's
threadgroups once all of the one before it have started, so the larger of two goes
first and the other fills the cores it leaves idle. A cycle takes 7% less time on an
M5 Max with one lane, 5% with four; with streamed experts, where only the passes
beside the load are paired, about 2%. Such a command takes a concurrent encoder,
whose barriers cost 0.3 us more each than the serial one's. Qwen4 would lose by it,
as nearly each of its dispatches reads what the one before it wrote.

On Apple10 and Apple11 the passes run on the matrix tile and read the step's
rows in place, each row through its route. That needs no copy of the routed
rows, which took 75 MB of scratch for a chunk of 2,048 rows of the 35B instead
of 2. On Apple9, and for oQh experts, the passes run on the staged tile, over
rows gathered by expert, except that a small step reads them in place too.

Beside the sums of 32 rows, a lane of the matrix tile is faster the fewer values
it holds. So there it looks a group of the IQ1, IQ2 and IQ3_XXS formats up twice,
once for each half of its inputs, and multiplies all rows at once. Up to 16 rows
it looks the group up once: a second time made decode steps of 8 and 16 rows
slower.

In small steps both passes of gated experts run in one dispatch, unless they stream: a
down threadgroup waits on a counter for its tile's gate/up threadgroups, for a
bounded time, and otherwise leaves its work to the last of them. The rows they
hand over go through `coherent(device)` pointers, because on a GPU of two dies a
plain pointer reads stale values.

#### Float projections

The router, GDN alpha and beta and the block indexer run in
`kernels/shared/gguf_float.metal`, which reads any format, each weight as its
exact fp32 value, and writes fp32. On the neural accelerators, which take no
fp32 operand, a weight enters as up to three bf16 parts that sum to it exactly,
so both tiles round only in the fp32 sums. `selectFloatPlan` takes the
accelerators where the grid is wide enough.

#### Rotated projections

A projection with a rotation (Ternary-Bonsai's PQ2_0) rotates its input once,
and all its quantized segments read that. In int8 activations on Apple10 the
rotation writes int8 rows with a scale for each block, over which it spreads a
row's values evenly.

All int8 activations are rounded by one rule,
`kernels/common/int8_activations.h`: the largest magnitude of a block becomes
127, or 255 between the passes of experts without a gate, whose rows are never
negative. The tests' references compute the same codes.

#### oQh tiles

oQh weights are decoded 64 inputs of 16 columns at a time
(`trellis_strip_sums`), on tiles of their own on every GPU: a matrix tile up to
64 rows and a prefill tile of 64 rows past them. On Apple9, whose lanes do not
hold runs of four inputs, the decoded weights are staged in threadgroup memory.

#### Tests and benchmarks

The CPU reference (`dev/tests/engine/GgufFormatReference.hpp`) is held to golden
hashes of GGML's own decoding. The Metal tests build on it: `gguf-preparation`
checks the planes, `gguf-dequant` the decoders, `gguf-projection` every tile in
every format and split, `gguf-moe` the experts and `expert-store` the streamed
ones. `SPLASH_TEST_FORMATS=NAME,...` runs a test for some formats alone.

`make benchmark-gguf-projection GGUF_PROJECTION_ARGS='q4k 5120 8192'` and
`make benchmark-gguf-moe` time single layers with cold weights on each tile and
mark the one that the device's plan takes. The constants of the calibration come
from them.

### Target attention

Attention runs once a layer for all sequences of a command: one projection for
queries and keys, then a split and a reduce. The projection packs four heads per
threadgroup (one 32-lane simdgroup per head, barrier-free). Its K-head
simdgroups also store each row's key and value in its page slot, through the
sequence's page table, so attention reads all K/V, the command's own included,
from the pages. The kernels are compiled for the page formats and for the
geometries in `kCompiledAttention`; a layer's variant says whether its queries
are rotated and whether it reads a sliding window.

On Apple10 and Apple11 a prompt runs in parts of 32 rows, each row for the query
heads of one KV head (`kernels/common/chunk_attention_tile.h`). Each simdgroup
of a part scores one page and all of them add the step's pages to the output, so
that the accelerators multiply whole pages. A layer of the 27B took 115 ms so
for 2,048 rows after 128K tokens, against 189 in tiles of 8 rows. Decode lanes
run in such parts too once they read enough pages.

Attention sinks are added to the softmax in the reduce, as a key without a
value. The reduce writes the input of the output projection itself, with the
output gate applied and the register tile's table where that is read.

`attention-variants` and `paged-attention-plan` test all of this; the second
takes minutes for a geometry, and the name of a section after its library runs
that alone. `make benchmark-attention-sweep` times layers over lengths of
history.

### Int8-activation prefill

Apple10 and Apple11 multiply int8 at twice their bf16 rate. With int8
activations, a prompt chunk of more than 64 rows therefore runs
`LinearTile::GgufPrefillInt8`. The activations round, and of the weights only
the mins of Q4_K and Q5_K, with the sums of coded inputs that they multiply: to
fp16 here, the sums to bf16 in an expert's pass. A projection takes this tile if
it has at least 512 inputs and outputs and all its formats are listed for the
tile.

Three lists in `metal/abi/QuantFormat.h` compile the kernels and are the planner's rule
(`quant_prefill_int8_inputs`): MLX affine 4- and 5-bit in groups of 64 (`af4g64`, `af5g64`) and Q4_K of
one scale and zero point a block (Muse Glimmer's INT4), whose codes a simdgroup reads from the planes, Q8_0 and
`af8g64`, whose codes are whole bytes there, and Q4_K, Q5_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS and IQ4_NL, on Apple11
also IQ2_XS, IQ2_S and NVFP4, whose codes a threadgroup [looks up](#looked-up-codes) for all of its row tiles.

First `gguf_prefill_int8_quantize` writes each 64-input group of each row as int8 codes with a scale of its own, so an
outlier costs precision only among its own inputs. Then the GEMM (`gguf_prefill_int8_<format>_<e>`,
at every epilogue one dispatch per format over its segments) feeds the weights' 4- or 5-bit codes straight from
the planes into int8 `matmul2d` fragments and folds each group's affine correction once in fp32. A SwiGLU's up takes
the codes of its gate.

A tile is 32 rows by 32 columns. `af4g64` loads each group's scale and zero point with the group's codes: loaded at the
group's fold they were a second round trip to memory every group, the
largest part of what the tile lost to a plain int8 GEMM. `af5g64` and the MoE experts' passes below keep loading
them at the fold, where holding them over the matmuls took more time.

Threadgroups take several row tiles of a column before the next column, so that
a column's weights stream once for all of them while their activations stay
cached (`ops::int8PrefillWalk`). Other rules of the plan (stacks of row tiles,
teams of simdgroups, the shape of the grid) keep cores busy on short chunks;
`KernelSelection.hpp` states them, and none changes a bit except the K splits of
the teams.

A row's result depends on how many rows its chunk has, those of the lanes beside
it included, but not on their values. A DFlash2 draft prefills on the bf16
tiles, since it gains nothing here and its context projection would set the size
of the scratch.

Muse Glimmer, which rounds in every step, runs up to 32 rows on the matrix
tile's int8 form (`LinearTile::GgufMatrixInt8`).

#### Looked-up codes

The IQ formats and NVFP4 hold indices of grid entries or codebook values, whose
int8 products are exact. A simdgroup has no time to look up the codes for its
own 32 rows. So a threadgroup of up to eight row tiles shares the work: its
simdgroups look up 256 inputs together into one of two stages in threadgroup
memory while their products run from the other
(`kernels/common/gguf_prefill_int8_stage.h`). A chunk with fewer than 24 tiles
of 32 rows by 32 columns for each core keeps the bf16 tiles, as cores would
idle.

A product's sums are converted, scaled and added in fp32, a fold. Where a scale covers
only 16 inputs (IQ2_XS, IQ2_S, NVFP4) both products of 32 inputs start before either's
sums are read, for one fold. For the IQ2 formats that pays on Apple11 alone.

NVFP4 on Apple10, and Q3_K and Q2_K everywhere, keep the bf16 tile, though int8 took 9%
and 21-45% less time. With them in int8, `auto` moved Qwen3.8-27B's next tokens 1.8 times
as far from `bf16` as another cut of a bf16 prefill does, against 1.0 without (NVFP4), and
2.6 times against 2.0 (Q3_K and Q2_K, in UD-IQ3_XXS). Apple11 takes NVFP4 in int8, where
this was not measured.

A MoE target's experts take int8 rows too, in chunks that give each expert
enough routes (`ops::moeInt8Routes`), pass by pass as the formats allow. The
chunk's rows are rounded once for all experts (`kernels/shared/moe_int8.metal`).

Experts without a gate (Mistral 5's) choose for each pass, by its format. In IQ1_S and
IQ1_M a weight and its group's scale make a whole byte. A pass over them takes int8
rows, rounds no weight, and folds once in 256 inputs
(`kernels/common/moe_int8_blocks.h`). In IQ3_S, IQ3_XXS and IQ2_XXS the grid alone is
whole bytes, and a pass scales its sums for every 32 inputs in fp32
(`kernels/common/moe_int8_groups.h`). In every other format a pass runs in bf16. The up
pass, in int8 or bf16, codes its outputs where the down pass takes int8 rows; they are
never negative and count from 0 to 255. The registers a tile holds limit its speed:
tiles of more than 32 rows take longer.

On Qwen4-35B-A3B UD-Q4_K_M the experts add no rounding that shows: `auto` moves the next token 1.20 times as far as another
cut of a bf16 prefill does (KL), 1.21 times with the experts in bf16, and on Qwen3.6-35B-A3B UD-Q4_K_M about 1.4 times
(19 prompts of up to 6.4K tokens). Flint's and Qwen3.8-Flash-Next's were measured with the rest of
[`auto`](#auto-against-bf16), Qwen3.5-122B-A10B's not. MLX's 4-bit experts: against
1.7.0, whose dense projections already round, the next-token KL is 1.3e-3, the most likely token the same at every
prefix.

#### `auto` against `bf16`

What `auto` moves against bf16 ([activation precision](server.md#activation-precision)): over 24 prompts of 340 to 30K
tokens the true tokens stay as likely on Qwen4-35B-A3B UD-Q4_K_M (NLL +0.003 +- 0.007, 1.35 times the KL of another cut
of a bf16 prefill), as in answers after 16K to 98K (-0.0015 +- 0.002 over 117 windows of 512 tokens, 1.17 times), there
on its MLX 4-bit and UD-Q2_K_XL files too (-0.0021 +- 0.0024, 1.19 times, and -0.0003 +- 0.0016, 1.23 times) and on its
UD-IQ2_M after 4K to 24K (-0.0006 +- 0.002 over 60, 1.18 times); on Qwen3.8-Flash-Next UD-Q2_K_XL, which runs the experts
of 22 of its 48 layers in INT8, after 4K to 24K (-0.0006 +- 0.0036 over 66, 1.14 times); on Flint UD-Q4_K_XL after 4K to
49K (+0.0014 +- 0.0079 over 117, 1.26 times); and on Muse Glimmer INT4-Q4_K (+0.0006 +- 0.0047),
whose KL on the three of 14K to 30K is 2.0e-3 to 2.8e-2. Bf16's own KL in that table is of a prefill cut elsewhere, on
that GGUF one that ends 64 tokens sooner. On Muse Glimmer IQ3_XXS the median KL is 1.6e-3, bf16's own 0.6e-3, and the
NLL +0.005 +- 0.014. Rounding while the INT4 writes too takes the KL's geometric mean over 21 windows from 1.6e-3 to
2.3e-3, their mean staying 4.5e-3, and its mean over 56 requests of 90 to 230 tokens from 0.97e-3 to 1.66e-3 (NLL
+0.002 +- 0.005). A request that writes beside others then differs more from the same request alone, whose steps run
other tiles: a mean KL of 1.2e-3 over 588 rows of text, where `bf16` steps give 0.15e-3, but lies no further from `bf16`
than alone (1.6e-3 against 1.7e-3).

### LoRA updates

See [how the engine applies LoRA updates](lora.md#lora-updates).

## Sparse attention

The attention layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B are sparse (QSA).
Once a history holds more than 512 complete blocks of 4 tokens, a row attends
the 512 blocks that its indexer ranks highest, and the tokens after its last
complete block. A layout declares this with `Reads::SelectedBlocks`. Such pages
store a block's values contiguously (`_vt` in the kernel names), as its keys
are; a dense page loop runs faster over values stored by dimension.

### The index

The indexer has four query heads and one key head. Each complete block has one
pooled bf16 key, in the index plane of its page's extent, apart from the page's
K/V. A page whose K/V goes to the SSD keeps its index in memory, so blocks can
still be ranked. The raw keys of up to three tokens of an unfinished block, the
pending keys, belong to the sequence's state, as no page holds a raw key.

A step projects its rows' indexer queries and keys, pools the blocks its rows
complete, scores every complete block for each row, and selects the best 512
into a bitmap by a radix select (`kernels/shared/block_indexer.metal`). The
scratch for this lies over the memory of the layer's mixer and FFN, which do not
run meanwhile (`QwenTargetScratchBytes::transient`).

For long prompts on Apple10 and Apple11 (`ExecutionPlans::indexerCodes`) the
ranking first scores by INT8 codes and then scores again, by the bf16 keys, only
the few hundred blocks near a row's threshold. The bound for "near" takes the
errors of the heads for independent, which they are not quite. On prompts of
128K tokens one row in 3,000 or more swaps one of its 512 blocks for another,
mostly between scores that tie. This holds under both values of `--activations`.

### Decode steps

A prompt's rows are final, so the blocks they complete go into the index at
once. A decode step's rows are a tree of which only one path stays, so nothing
enters the index until acceptance:

- A row that completes a block pools it from its own path's raw keys into a
  block key of its own.
- A row scores blocks before the anchor from the index, and blocks that its path
  completes from those block keys. Both run as the same matrix product, so a
  chain's rows select, bit for bit, what its tokens would select decoded one a
  step.
- Its bitmap names the blocks it reads. Inside the verify block, a mask keeps a
  row to its ancestors.
- After acceptance one commit writes the path's block keys into the index of
  every layer, and the new pending keys into the state.

### Attention over the selected blocks

Four rows attend through one list, the union of their blocks in block order,
with a mark for the rows that attend each (`PagedAttention::addBlockLists`). The
splits divide the list and mask each row's product. On Apple10 and Apple11 a
prompt chunk runs kernels of its own, in the form of a dense chunk's parts
(`kernels/common/sparse_chunk_tile.h`).

The union of four rows grows with the history, from 1.2 times a row's 512 blocks
at 2K tokens to 2.3 at 127K. So where pages are INT8 and a KV head has eight
query heads, a chunk that selects blocks shares a list between two rows only.
There the queries and weights are 16-bit integers, whose high and low bytes run
as INT8 products with exact sums. That rounds less than bf16 queries do, so
`--activations bf16` uses it too. Under `auto` the queries and weights are
8-bit, which halves the products.

`make benchmark-attention-sweep ATTENTION_SWEEP_ARGS='--shapes fn --qsa shared'`
times the sparse kernels, and `--qsa indexer` the indexer.

### Blocks on the SSD

A command reads K/V that left memory through its `model::SpilledKvReads` ([KV on
the SSD](server.md#kv-on-the-ssd)). In a decode step, a host step after each
layer's selection finds the listed blocks in the hot block cache
(`KvBlockCache`), reads the missing ones, and gives the attention a location for
each. In a prompt, `KvHistoryStream` stages one layer's pages at a time, and the
usual kernels run over the staging. A command none of whose requests has such a
page encodes as if spilling did not exist. A family declares its block size and
row counts in `model::SparseKvShape`, from which the memory plan sizes the
cache.

### Attention over selected tokens

Mistral 5's attention layers rank single tokens. `ops::TokenIndexer` gives each row a
query a head, one key and a weight a head, and scores a past token by the weighted sum
of its key's positive products with the queries. Queries and keys are INT8 under both
values of `--activations`. Among equal scores the lower position wins, so a row selects
the same tokens alone and in a tree. Up to 2,048 tokens all are attended; up to 6,144 a
row ranks all scores. Past that a token of every page gives a bound that some 3,600
tokens reach, and the row ranks only those; a row whose list comes out too short or too
long ranks every score instead, so the bound decides nothing but time.
`ops::TokenAttention` gathers the chosen tokens' K/V, one head that all query heads
read, and cuts a decode row's sum into the same parts whatever the step holds. A token's
slot, page and values are loads that wait for one another, so the products of a step
share the values' addresses.

## Delta product

`ops::DeltaProduct` (Mistral 5) is a linear attention whose state S, 64 x 128 a head,
takes three updates a token: S = d S once, then S += b (v - S k) k' for each; the token
reads S q after the last. A prompt runs in blocks of 16 tokens, three products and a
triangular solve of their 48 updates (`kernels/common/delta_blocks.h`). Blocks form a
chain, so four simdgroups share sixteen state rows and pass each other sums, and a
dispatch scans the run of tokens that the one before it solved while it solves the next
(`kernels/prefill/delta_product.metal`). The accelerators sum in fp32 and read each fp32
operand as the sum of two halves, as GDN's scan does; GPUs without accelerators run the
same blocks in fp32 (`delta_product_alu.metal`). A decode step writes its rows' updates
to a tape; a row takes those of its path in the tree, and the next step folds the
accepted rows into the state.

## Streams

`ops::StreamMix` runs a residual of several streams with constant weights: a sublayer
reads their weighted sum, and its output joins each stream, which keeps a part of
itself. Writes wait for the next layer's pass, so a layer stores the streams once. Where
a prompt's FFN takes int8 rows (`LinearPlan::int8Input`), the pass before it codes them as
it norms them and leaves out the bf16 ones. A prompt's streams are stored in bf16, as
Mistral keeps its own; a decode step keeps fp32, with which it is no slower. Over 52,000
positions of IQ3_XXS the bf16 did not move the loss by 0.001.

## Latent attention

DeepSeek-V4.1-Flash's layers attend latents (`model/DeepSeek41Target.hpp`,
`ops::LatentAttention`): a row's 64 query heads share its keys, latents of 512
values that are their own values too, beside a sink per head. A row's keys
are the window, the latents of its layer at the last 128 positions, and up to
512 compressed groups of its KV source that its indexer selects. The KV
sources are the compressor layers, each of which compresses the projections
of its rows into groups of one position or, a paired source, of two; the
layers after one up to the next read its groups. The engine keeps them as
follows:

- A sequence's pages hold each KV source's groups (`QwenHybridLayout::kvLayout`,
  a layer of one head of 512 per source): a group's latent as the key at the
  place of the position that completes it, its index key in that place's
  value, token-major. They are BF16 whatever `--kv-format` says, which holds
  their FP4 values exactly (`fixedKvFormat`); half the places of a paired
  source stay unused.
- A sequence's state (`gdnStateLayout`: the auxiliary bytes of its state
  cells, 5 MiB) holds each layer's ring of its window's last 128 latents and
  each paired source's open group, the fp32 kv and gate projections of a
  group's first position until its second arrives.
- A step's rows attend the ring before the step and the step's own latents
  (`LatentAttention::SplitKeys`), and the groups through the sequence's page
  table. A prefill stores each source's groups as its rows complete them, of
  the open group's projections too, and writes the rings and open group after
  its rows and at each state capture. A decode step stores the groups of all
  its rows, which the next step's rows overwrite where they were not retained,
  and leaves the state to its commit, which writes each lane's rings and open
  groups after its retained rows (the row mask its acceptance wrote, a chain's
  first rows) from the step's latents and projections.
- A decode step runs through the target's own layer loop (`addPrefill` with a
  decode chunk), as main's targets do, over lanes whose rows are chains: each
  row's path is every earlier row of its lane, which the ring and the open
  groups assume. Its proposer packs the step's rows on the device
  (`ops::DraftSelector::addVerifyRows`); the target gathers them into lanes of
  the step's lane cap of rows each (`deepSeek41LaneStride`,
  `LatentAttention::addLaneRows`), with their positions and each lane's row
  count, past which its rows attend nothing and route no expert, and scatters
  its final norm's rows back for the head. A lane's rows so run alike whether
  a draft proposed them or not. DSpark's tree is the chain of its proposals
  (`dspark_tree`), its confidences their draft probabilities, or a host chain
  in their place: the tokens a grammar or a thinking end forces, or a lookup
  chain where its chances promise more than DSpark's last tree; without a
  draft a lane's tree is its anchor and its host chain. Neither draws
  children, so a sampled row draws from the target's distribution and a lane
  keeps a proposal where it is that draw.
- A prefill runs a layer's queries, attention and output projections in tiles
  of 1024 rows, and of 512 in its indexer layers, each sequence's rows of a
  tile through its indexer in pieces whose scores of every group fit 64 MiB.
  A layer's passes run one after another, so tiles of few rows leave a large
  GPU's cores idle. Its indexer layers wait for the host after every tile:
  their scores grow with the context,
  and a layer's attention of a command's 8192 rows at 60K tokens took 2.5 s
  on an M4 Pro and past Metal's 5 s bound on a wait while it was hot
  ([Host steps](#host-steps)). A step of more than 16 rows
  multiplies each row's 64 heads by its keys, and their weights by the keys'
  values, in 8x8 simdgroup matrices (`latent_attention_scores_mma`,
  `latent_attention_values_mma`: bf16 products and fp32 weights summed in
  fp32), 6.7 times faster at 256 rows than the passes a decode's few rows
  take, which split their keys into parts instead.
- The runtime's arenas hold no paged attention's scratch for it
  (`QwenTargetGeometry::pagedAttention`): the target keeps its own, a
  prefill chunk's and a decode step's, beside them (`qwenTargetScratchBytes`).
- The Engram layers' table rows stream from the split GGUF's last part, one
  table of every Engram layer's heads whose hash the metadata states; each
  layer's offsets count from its own first row, where the metadata's
  absolute offsets put its first head
  ([PLE table streaming](server.md#ple-table-streaming), the same `SparseRowStore`): a
  prefill hashes its rows' n-grams on the host and stages their rows before
  its command, and reads the next command's rows ahead while it runs; a
  decode step hashes them on the GPU from each lane's prior tokens and its
  gathered rows and stages them in a host step of its command. They never load whole: `--ple-memory off` is
  refused (`StreamedPart::streamsOnly`).

## Neural Engine prefill

For a dense target, a prompt's FFN can run on the GPU and the Neural Engine
(ANE) at once (`runtime/ops/AneFfn.cpp`). The FFN is split by intermediate
channel: the GPU runs the leading channels on its usual tiles, the ANE the rest,
and the GPU adds the two parts of the down projection. A dense target's mixers,
decode and the last layer of a prompt stay on the GPU, and so does the whole FFN
if a [LoRA update or saved replacement](#lora-updates) changes one of its projections. Where the
FFN's output passes a post norm (Muse Glimmer), the norm runs in the join, as it
needs the whole output. A MoE target gives the ANE its [mixers'
projections](#mixers-of-moe-targets) instead. Both are an `ops::AneSplit`, which
holds the programs, the hand-over, the breaker and the pause.

The ANE is driven through a private framework (`runtime/ane/Program.mm`), so
everything about it can be missing or can fail, and nothing may depend on it:
whatever goes wrong, the GPU runs the whole FFN.

### A split command

The ANE runs one program with int8 activations, which are rotated first, and
int8 weights. It has a function for every 128 rows from 512 up, as an evaluation
costs its function's rows whatever it is given. The GPU requantizes the ANE's
weights from the block planes one layer ahead, into two alternating sets of
surfaces, so the weights exist once more only for two layers.

A command of 1,024 rows or more runs as two steps, halves of its rows. While the
ANE runs one half's FFN, the GPU runs the other half's mixer. This is allowed
because a step's mixer needs only the K/V and state of earlier rows, which the
step before it wrote at the same layer. Commands of one step and of two each
have a share of their own, both within the one program: the ANE's channels lie
in descending order, so each share is a leading part of the same surfaces.

A shared event orders the ANE's evaluations between the GPU's packing and the
join. All evaluations of a command are queued when it is submitted. The ANE's
client takes at most 127 in flight, which limits a model to 128 layers in one
step or 64 in two (`AneFfn::fits`). Metal fails a buffer that waits more than 5
s for an event, so an evaluation gets 2 s.

### Mixers of MoE targets

The rows of an expert tile route apart, so the experts leave the ANE nothing to
split. Every mixer of a Qwen MoE target begins with one dense projection of all
rows, which the ANE takes whole (`runtime/ops/AneMixers.cpp`). Its layer waits
for it, so one chunk alone would leave the GPU waiting too. A command therefore
holds two chunks, the halves of its rows, at most 4,096, in whole attention
tiles, which take turns at each layer (`QwenTarget::addOverlappedLayers`): while the ANE projects
one chunk's next input, the GPU runs the other's mixer and experts. The second
chunk finds the state and K/V that the first left at that layer. The first
layer's projection runs on the GPU, as nothing could run beside it.

Two chunks leave the ANE idle half of the time. A longer command, of at most
8,192 rows, holds three or four and gives the ANE the mixers' output projections
too (`QwenTarget::addStaggeredLayers`). A layer then runs in two parts, up to its
output projection and from there to the next mixer's input, and each chunk's
first part is followed by the second part of the chunk before it, so that every
projection has a long part to end in. On an M3 Ultra the ANE then works 70 to 78%
of the time and the GPU over 97%. Several prompts of a command may cross from
chunk to chunk, as each boundary has a cell for their states
(`PrefillArena::groupCell`).

- The ANE computes in fp16 and takes values under 2^-14 for zero. Each layer's
  weights are therefore scaled by the largest power of two that keeps every sum
  in range, and rows by their largest magnitude; the join undoes both.
- A row's result depends neither on its place nor on its neighbours.
- The chunks share the prefill scratch except for the few tensors that live
  across a turn (`ownsRows` in `Qwen4Steps.cpp`), and such a command has no lead.
- Beside decoding lanes a command holds one chunk at most, so that the
  [gap](#units-and-passes) stays what it is; its halves take turns where it
  reaches the split's least rows.
- Targets whose experts stream, whose layers wait for the SSD, stay on the GPU, as
  do Inkling 2 and Flint, whose mixers start with other work, and Mistral 5
  (`QwenHybridLayout::overlapsMixers`). So do an adapter's projections and the
  outputs of a target of more than 64 layers: each hand-over ends a command
  buffer, and the queue holds 512.

The start chooses the least rows of a split command and of one with the outputs,
which cost a short command more in its experts' tiles than they save
(`engine::finishAneMixers`). It times whole commands of five layers on the GPU
alone and in both forms, at 4,096 rows there and back, so that a Mac that slows
down favors none, then down by halves while the split gains 5%. Where the outputs
lose at 4,096, it times 8,192 with them against two such commands. The result is
remembered as below. The split takes its surfaces and the further chunks' scratch
whole or not at all: it runs where the plan still holds the context asked for and
as many requests at once.

Against the products in fp64 the ANE errs as much as the GPU's bf16 outputs do,
0.17%. It moves the next token's distribution as far as a prompt cut at other
rows moves it on the GPU alone: a KL of 7e-3 to 1.6e-2 against 6e-3 to 1.4e-2 on
Qwen4-35B-A3B and Qwen3.8-Flash-Next.

### Set-up

`runtime/engine/AneSplitStartup.cpp` sets the split up in two parts. Before the KV
pool is allocated, it decides whether a split may run and reserves its memory.
As the last step of the warm-up it finds the share, builds the program and
checks it.

The split's memory comes out of the KV cache's. With `--max-context` the split
gets at most the channels that still leave that context. Without one it leaves
at least half of the context that the GPU alone would have. The plan always
reserves the largest split that may run, whatever is chosen later, so that every
start of a model on a Mac serves the same automatic context. A relaunched engine
keeps the first engine's context and takes a split within it, unless the Mac's
budget shrank so that the plan holds less; then it serves that.

The share comes from a calibration (`AneFfnCalibration.cpp`). It times a few
layers at two shares and fits a layer's time as the longer of the ANE's part and
the GPU's, where the GPU's part also pays for the bandwidth the ANE takes. A
split must gain 5% on the GPU alone, and its least chunk is the one from which
no larger chunk loses more than 2%. As the timings of a Mac move while the ANE's
programs compile, each split layer is timed right after the same layer on the
GPU alone.

The result is remembered for the Mac, the model, the build of macOS and of the
engine, `--activations` and the units that the plan holds. Timing every start
would cost seconds, and a stray timing would compile a new program. Three rules
keep a bad calibration from staying:

- "No split gains" is never remembered, as another client of the ANE can cause
  it.
- A record carries what it rests on: what a full chunk's FFN took the GPU alone,
  what the prefill took beside it (the mixer), and what the check below took the
  ANE. If one is more than a tenth longer than this start's, the Mac was busy
  then, and the start calibrates again. None of them tells alone: load on the
  FFN's timing shortens the mixer. An M6 that is warm takes a tenth longer than
  a cool one, for the prefill and the FFN alike, so the FFN may be longer by as
  much as the prefill was. A start on a busier Mac keeps the record. All this
  adds one command of four FFN layers to a start.
- `--recalibrate-ane` ignores the record.

Before it serves, every function is checked against the GPU alone over two
layers (`AneFfn::verify`). The ANE's output starts as NaN, so that rows it
leaves out show, and the error may be at most 10% of what the ANE adds. Int8
leaves less than 3%.

Some Neural Engines refuse a function wider than 16,384 channels. A split
refused above that is cut to it and tried again. When the ANE refuses a model's
split in two starts in a row, later starts leave the GPU alone, and the plan
holds no split, until something in the key changes or `--recalibrate-ane` is
given.

The first start compiles the program, which takes 9 to 30 s; later ones load it
from the ANE service's cache in about 0.1 s. The service holds up to 0.7 GB for
a program outside Metal, which only the host's free memory shows. All work of
the private client runs on one queue at user-initiated priority. At the default
priority, evaluations behind another client's took 234 ms instead of 12.

### Failures and pauses

The split has two ways out while serving:

- It stops for the life of the process when an evaluation fails or takes longer
  than 2 s, or when the join reads a value that is not finite: the ANE computes
  in fp16, whose range a layer can exceed. The CPU then releases the GPU's
  waits, and the same chunk runs again on the GPU alone.
- It pauses for 5 minutes when a command's evaluations took as long as the GPU
  alone would have (`ane_ffn::Breaker`), because another program uses the ANE.
  The results are kept. After the pause one command probes: if it wins the split
  resumes, and if it loses the split stops. The calibration stays, as a new one
  beside the same program would be worse.

A paused or stopped split gives the same answers as `--disable-ane`. The log
names each case, and also commands whose buffers were late because the GPU was
busy with another program's work. The idle release unloads the program, and the
next request loads it again; one that does not load within 10 s stops the split.

### Rounding of the split

The ANE's int8 activations move the next token's distribution. On Qwen3.8-27B
the KL from the GPU alone in bf16 is about 3e-4 at a share of 0.21, and 4e-3 on
an M6, which gives the ANE up to 0.97. The likeliest token stayed the same
wherever it led the next by 0.1 or more. The int8 activations of the GPU's own
tiles move it by a similar amount. `backend-benchmark --ane-ffn-share` runs a
given share.

### Tests of the split

`ane-ffn-calibration`, `ane-ffn-breaker` and `ane-split-startup` play timings,
failures and starts without an ANE. `ane-ffn` compares the split with the GPU
alone and injects each fault of an evaluation, `ane-mixers` does so for the
mixers', and `overlap` runs whole commands of two to four chunks; `handoff` and
`ane-program-faults` do the same for the event handoff and the private client.
The ANE cannot share Metal's shared events under the validation layer, so the
parts of `ane-ffn` that evaluate run without it.

## Image and video generation

[`splash generate`](generate.md) runs without the server and the engine's
scheduler, caches and protocol. `server/generate.py` makes every choice of a
generation: it installs the model, turns the prompt into tokens and the
pictures into pixels, and picks the noise levels of its steps. (`--rewrite`,
which makes nothing, is a client of a running server's HTTP API,
`server/rewriting.py`.) A server with `--generation` runs the same command for
each request, a process at a time (`server/generation_jobs.py`): it reads the
request's fields and files (`server/dialects/generation.py`), has the command's
parser check them, and follows the command's `--json` events. The process the
command starts, `build/splash generate MODEL_DIR`, makes that one output
(`runtime/diffusion/Command.hpp`, `Generator.hpp`): it reads the request
(`Request.hpp`), a line of JSON and then the pixels and the sound samples of
what it is given, from stdin, and writes one JSON event a line to stdout.
`runtime/diffusion/` uses the operators, the Metal backend and the SSD readers,
and nothing in `runtime/engine/`; `make architecture-check` holds it to that.

A request passes through four parts, each of which holds memory only while it
runs. Only the denoiser loads before the others, without its blocks, so that a
request that takes too much memory, or an adapter that does not fit the model, is
refused before the prompt is read: about 1 GB for the default model, most of it
the adapter.

| Part | Computes |
| --- | --- |
| `TextEncoder` | The states of a Qwen3-VL for the prompt, its pictures, or a video's frames two by two, through the vision tower of `ops/Vision.hpp`, or of a Qwen3 for a prompt of text alone: those after the last layer that its file holds, the 50th of the 64 of MiniMax-H3's, the 36th and last of Qwen-Image's, or after the layers that the denoiser reads (`Denoiser::textLayers`), the 35th of the 36 of Z-Image's and 13 of the 36 for Ideogram's. Also those of rows that another program gives with their places and with what the vision tower adds to them, with LoRAs of the layers, and what the tower alone makes of a picture for such rows. |
| `Denoiser` | A latent from the seed's noise, in the request's steps. |
| `PixelDecoder`, `PixelEncoder` | A latent's pixels, in fp32, and the latent of a picture or a video, such as a video's first or last frame. |
| `Autoencoder` | The same of any of the files, and of the sound's, with the axes, statistics and ranges that ComfyUI's model of the file has. |
| `AudioDecoder`, `MediaWriter` | The sound's samples, and the file, which has its name only once it is whole. |

Beside them a request may have a [`Preview`](#previews) after each step.

### The denoisers

`Denoiser::load` makes the model that a checkpoint
holds, and nothing else asks which it is. `Sampling` takes the latent from noise
through the steps, whatever model predicts its velocity at each of them.
`MiniMaxDenoiser` is MiniMax-H3's and MiniMax-H3-Image's, and `MiniMaxSequence`
what it computes on the CPU around its blocks: the rows of the text, of what is
given and of the output, their places, and what a step's time makes of the
blocks' modulation and the output heads. Another program may give each of the
output's rows a level of its own, as ComfyUI's masks do, in 256 steps: then each
level that occurs has a modulation and an output map. What a level makes of a
denoiser that only scales and gates its rows, as the other families do, is in
`LevelModulation`.
`QwenImageDenoiser` and `QwenImageSequence` are Qwen-Image-2.1's. Its prompt,
with the pictures to edit where the text names them, is at noise level 0 at
every step and attends nothing of the output, so it comes out the same each
time. The first step alone runs it, in each block ahead of the output's rows,
and the block keeps its keys and values for them ([`KeyCodes`](#diffusion-kernels)), which
takes 80 MB for a text of 300 tokens and 1.1 GB more for each picture, and
nearly twice as much where every block attends in bf16, as on an M3 or M4. A row
is one place of the latent, where MiniMax's is 2 x 2, so a picture has four
times as many rows. After the first step the latent is about 2% off an fp32
reference's. The later steps widen that by as much as the prompt leaves open:
finished latents were 2 to 11% off at 512x512, and 26% at 1024x1024 where a head
was held another way, in a picture as good. From the very noise a picture was
made from, the model edits it oversharpened and oversaturated, by the release's
own code too
([diffusers#14824](https://github.com/huggingface/diffusers/issues/14824)), so
the frontend makes the seed of an edit's noise from the one given and the
pictures (`noise_seed`).
`ZImageDenoiser` and `ZImageSequence` are Z-Image's. The prompt and the output are
one sequence, each filled up to a multiple of 32 rows by copies of a row that the
model learnt, and all of it is at the step's noise level, so that the prompt's
rows run at every step. Before that two blocks refine the prompt's rows alone,
once (`refineText`, which MiniMax's text goes through too), and at every step two
more the output's, ahead of the 30 over the whole sequence and in one `BlockStack`
with them. Each block of a step has a map of its own from the level to its scales
and gates. All of these would take half a gigabyte in fp32, so each is loaded once,
makes the tables of all steps, and goes. At the first step's level, pure noise, the
last four blocks widen what those before them have rounded about ten times: the
velocity was 0.7% off an fp32 reference's after 26 blocks and 3 to 7% after all 34,
as that of a reference was that rounds to int8 and bf16 alike, in three samples at
512x512. The steps go along the velocity, by Euler's rule, as the release's own code
does. ComfyUI's template takes a rule of the second order (`res_multistep`), whose
picture of the same noise differed in small details alone.

`IdeogramDenoiser` and `IdeogramSequence` are Ideogram 4.6's. The text, the
pictures to edit and the output are one sequence, in which all rows attend each
other at every step under one modulation, so nothing can be kept from a step to the
next. A row of the output is one place of the latent, and one of a picture 2 x 2.
The text encoder reads the prompt alone, never the pictures. Its states after 13
layers go side by side, 53,248 values a token, through one layer, whose weights
take 1 GB in fp32: the CPU reads and multiplies them 512 outputs at a time.
The latents have statistics other than the autoencoder's
(`kIdeogramLatentScales`), and the denoiser goes between the two. On the released
weights one step from noise is off ComfyUI's own code in fp32 by 2.2 to 2.3% at
512x512, by 2.5% at 2048x2048 and by 1.8% with a picture to edit; at 512x512 by 2.2 to
2.8% beside the Neural Engine, and by 1.4 to 1.5% where every block attends in bf16.
The steps in which the composition is still open widen what rounding leaves: of one
prompt at 512x512 the finished latents were 61% off, and 27% in bf16, in the same
poster as good, whose edges lay elsewhere.

### Edits that keep the rest

An edit by Ideogram's model (`Snapback`) is made at
its first picture's size cut to whole 32s, brought back to that size, and takes
from the picture all pixels but those near a change, on the CPU. This is what the
release does (its [`diff_snapback`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/snapback.py)) in the form that ComfyUI has it: on the same
bytes the two differ by 1 of 255 in 2 values of 100,000.

### The transformer block

The text encoder, a denoiser's text refiner, the denoisers and
MiniMax's pixel decoders are the same transformer block in different shapes: an
RMSNorm or a LayerNorm, heads that may rotate, attention over all rows or over
those before an end each row has, SwiGLU, and an update that a table shifts,
scales and gates by the class of a row. `Block` encodes it for all of them. A
model without modulation has a table of zeros and ones, and a LayerScale is a
gate. Z-Image's and Ideogram's blocks have one more RMSNorm on what each half
adds, ahead of its gate (`BlockShape::updateNorms`). A row's size is known only
once all its tiles are there, so the update waits in bf16, over the rows that it
was made of, which nothing reads any more, and a pass of its own adds it. The
Neural Engine's sums are whole rows already, and the pass that adds them takes
the norm along. On a 16-core M5 Pro the norms of both halves take the GPU 2% more
of a block of 4,096 rows.

### Weights in int8

Projections are int8, as Comfy-Org publishes them, or
floating point, which becomes bf16. int8 weights have a scale an output, and
each group of 256 inputs is rotated by a regular Hadamard matrix, which spreads an
outlier over its group ([ConvRot](https://arxiv.org/abs/2512.03673)). The activations are rotated alike and take one scale a
row, so a projection is a matrix product of int8 by int8, summed in int32:
exactly with matrix units (M5 on), to fp32's precision without. A text
encoder's embeddings may be stored so too: the CPU rotates back the few rows
that a prompt reads. `BlockStack` reads the blocks from the SSD ahead of the
GPU, into two slots that come around, and keeps in memory only as many as the
drive does not keep up with at half its rate (`ReadPace`), which it learns from what
a block's reads take of the time until the GPU needs it: none of a video's on a
Mac's own SSD, some of a small picture's, whose blocks run faster than they are
read. A drive has bad moments, its own or by another program: while blocks stayed
only once the GPU had waited, a step of Qwen-Image-2.1 at 1024x1024 on an M6 of 24 GB
took 3.1 s then in place of 1.8. Of its 32 blocks, 0.22 GB each, 15 come to stay
there within a picture of 8 steps and 18 within four, and on an M5 Pro none, but 14 at
768x768 and 22 at 512x512. `splash generate` refuses a request whose need the GPU's
working set does not hold. `splash steps` refuses none for that, as ComfyUI would then
load the whole model in its place.

The text encoder's reads alone go through macOS's file cache, where that has room
for the file and a quarter more (`fileCacheHolds`): each prompt reads all its layers
once, and the next one, of a later `splash generate` too, finds them there. On an M5
Pro of 48 GB a prompt took Qwen's encoder of 9.4 GB 0.2 s so in place of 0.6, on an M6
of 24 GB 0.3 s in place of 1.2, and MiniMax-H3's of 27 GB on the first 0.7 in place of
1.9. The first prompt pays for it: 0.70 s in place of 0.68 with Qwen's on the M5 Pro,
2.2 in place of 2.0 with MiniMax-H3's, and on the M6 1.35 in place of 1.2 with Qwen's.
They are clean file pages, no memory of the process: macOS drops them for whatever
asks for memory. The denoiser reads around the cache, as every step reads its blocks.

### Steps for another program

[`splash steps`](steps.md) lets a program such as
ComfyUI take a latent through the steps itself. `Denoiser::denoise` is a loop over
the same calls: `hold` computes what a sequence of rows has in common at every noise
level, `expect` makes the modulation of the levels to come, and `Held::velocity` runs
a step. So a latent of `splash generate` is, bit for bit, one that another program gets
in steps of its own from the same rows, which the tests of each family check through
the pipe. The blocks stay with the denoiser from step to step and from request to
request (`BlockStack`), and sets of LoRAs over one file run the same ones. A tensor
that the other program has in place of the file's comes from a checkpoint laid over the
file's (`SafetensorsCheckpoint`), so that no loader asks where one is from; its blocks
are not read ahead of a run, as the program gives tensors only while one waits.

### ControlNets

A ControlNet of the Fun kind is blocks of the denoiser's own kind in a file of
their own, over rows of their own, which start from the denoiser's as they enter its
blocks and from a picture or video to go by. After each block a layer makes of them what
is added to the denoiser's rows (`ControlNet.hpp`). So such a block is one more entry of
the denoiser's `BlockStack`, which holds blocks of several files, and a step runs an order
over them (`ControlOrder`): the two slots, the blocks read ahead, those that stay and the
Neural Engine's share are the same as without. A slot has room for the widest block of them
all, and a block that stays takes its own size: a ControlNet of 16-bit weights has blocks more
than twice as large as those of the int8 model beside it. The layer before the first block and the
input layer ahead of it make one map of a few inputs, which the CPU applies as a step
begins, but for Z-Image's second one, which takes rows that the GPU has just made. What
the layer after a block adds goes through the epilogue of a gated residual, the strength
its gate, and rows that get nothing, MiniMax-H3's sound, are of a class whose gate is 0.
Qwen-Image-2.1's prompt goes by nothing and stays the same from step to step beside a
ControlNet too, so both keep its keys, which are others than without it. No file marks a
ControlNet's attention for int8, so it is in bf16 unless a request asks otherwise. The
Neural Engine's search leaves these blocks' times out, as they do more, and has them take
the share that it found, but for Z-Image's, which run over the output's rows alone, on the
GPU as its refiners do. Beside a model with LoRAs, whose program has functions for their
updates alone, a second program takes them, that of the model without LoRAs, which macOS
mostly has already. Those of 16-bit weights run on the GPU alone. On a 48 GB M5 Pro a step
of Qwen-Image-2.1 at 1024x1024 takes 1.34 s, and with a ControlNet's 16 blocks 2.13 s, of
which the GPU works 2.10 s: 48 ms for a block of the net, which has one layer more and
attends in bf16, and 41 for one of the model. On a 24 GB M6 it is 1.78 s and 2.86 s, 65 ms
and 55. Z-Image's are published in 16 bits alone, and a block of them takes 77 ms where one
of the model's in int8 takes 39, on the M6 113 and 51.

### The text encoder's rows

A text encoder's rows stay bf16 (`BlockShape::bf16Rows`), rotated as its
int8 weights are, and the sums are fp32. ComfyUI, whose files these are, rounds
the activations of a denoiser and of MiniMax's pixel decoders to int8, but turns
a text encoder's weights back into floating point and rounds nothing, on every
device. In int8 the states of four prompts came out 3.9 to 4.5% off those that
the same weights of Qwen-Image's give in fp32, and the first token's 17%; in
bf16 they are 0.9 to 1.1% off, and the first token's 2%. What that costs is paid
once a prompt. On a 16-core M5 Pro Qwen-Image's encoder takes 0.2 s for 51
tokens either way, most of it for reading the weights, and 0.4 s in place of
0.24 for 500; MiniMax's, which reads for longer than it computes, 2.1 s for 500
either way, and 2.6 in place of 2.5 with two pictures among them. On a 10-core
M4, whose GPU has no matrix units, the layers run faster than on int8 rows, 0.28
s for 51 tokens in place of 0.33. The vision tower's weights are floating point,
and so are its rows.

### 16-bit weights

A checkpoint says by its tensors which weights it holds, a
projection at a time, and nothing else asks: the models in 16 bits
(`_in_16_bits` in `install/generation_models.py`) differ from those in int8 in their
files alone. Such a projection takes the rows in bf16, whose every value has an
exponent of its own, so nothing is rotated, and sums in fp32, and an adapter's
matrices are bf16 with it. F16 weights, an autoencoder's, lose three bits as
bf16: 0.17% of a row in the 97 matrices of MiniMax-H3-Image's decoder, where int8
costs 0.8%. `BlockStack` counts bytes: of twice as many a block, the two slots and
the blocks that stay take twice the memory. So do an adapter's matrices: with the
one for 6 steps MiniMax-H3's denoiser holds 1.4 GB before the prompt is read, and
0.7 GB in int8. The Neural Engine takes no part of a denoiser in 16 bits.

The threadgroups that run at once read the same weights, and a product is fast while
what they read stays cached, which weights of twice the bytes make harder. `productPlan`
says by the GPU how a projection's sums are made. On an M6 or newer:

- One of bf16 that adds to the residual takes wide rows in parts of 2,048 inputs, a
  dispatch each, in place of 8,192 as elsewhere. With a norm of the update each part
  rounds its sums to bf16, which put rows at most a twentieth further from an fp64
  reference's in six samples.
- The simdgroups of a threadgroup wait for each other before each 1,024 inputs
  (`DIFFUSION_STEP_INPUTS`), whatever the weights' type. Left alone they drift apart
  along the inputs and read more of the weights at once.
- A SwiGLU of bf16 weights makes the gates in a dispatch of their own, where the gated
  values go, and those in a second one. The two lie half a matrix apart: in one dispatch
  some threadgroups read the values' weights while others still read the gates'. int8
  weights, as fast in one, keep to it: in two the GPU's compiler multiplies their scales
  in another order, which changed some values in a million.

The last two leave every bit as it is. A 12-core M6 takes 92 ms so for a block of 4,128
rows of Z-Image's in bf16 and 105 for one of 4,096 of Qwen-Image's, where parts alone took
110 and 134, and for 4,300 rows of MiniMax-H3's 210 in place of 354, and in int8 113 in
place of 122. A 16-core M5 Pro gained nothing by them and lost up to a hundredth, and GPUs
without matrix units were not measured: all of these make a projection as they did.

### Packed weights

The denoisers and text encoders that others publish as GGUF, or in
fp8 or fp4 (NVFP4), run on the same kernels. `openCheckpoint` gives their tensors the
names that ComfyUI's model has, with the types of the file. A projection whose outputs
are in such a type, or some of them, is packed (`StoredProjection::packed`): `BlockStack`
reads its rows as the file has them into the slot, and at the start of the block's
command the GPU writes them out (`diffusion_written_rows`), into memory that all blocks
share, as only one runs at a time. So a slot, a block that stays and what the drive reads
have the file's size, types may differ within a projection, as those of a GGUF's gates
and of what they multiply do, and nothing after that knows of a format. The decoders of
the types are those that gather a language model's token rows
(`common/gguf_embedding_formats.h`); fp8 and NVFP4 take the form of blocks that they have
there as the CPU reads them. The scales that AWQ gives a projection's inputs go into the
weights in the same pass. The layers that the CPU computes with come through the token
gather itself (`SafetensorsCheckpoint::decode`).

They are written as bf16 rows, which round a value to 8 bits of precision, as ComfyUI
does, and the GPU computes as with 16-bit weights. Or, asked for
(`AskedArithmetic::packed`), as int8 ones, rotated and with a scale an output as
Comfy-Org's are, and all is as with those. That rounds each weight once more, by about
0.9% of the size of a row's. On a 12-core M6 the 177 million weights of a block of
Z-Image take 3.0 to 3.7 ms to write as bf16, which is what its memory gives, and 1.7 to
3.5 as int8, 2.6 of Q4_K. The block then takes 104 ms in bf16 and 55 in int8, at 4,128
rows.

The Neural Engine multiplies int8 alone. As their file has rounded these weights already,
it takes its share of them all the same, unlike of 16-bit ones: `AneBlock` has memory for
one block's int8 weights, which the GPU makes of its bf16 rows at the start of each stage
that has a run, and an int8 copy of the matrices of LoRAs (`int8Adapters`). So with the
default some of a step's rows are rounded once more, and Z-Image's step takes 2.62 s in
place of 3.70 (Q8_0, 1024x1024, on that M6).

### The pixel decoders

Which one a video gets follows from the autoencoder the
request names, as a language model's formats follow from its files:
`PixelDecoder::load` finds the released one or, for `--fast-decoder`, NVIDIA's
Sol-H3-VAE, distilled from it to 24 blocks in place of 36 and to do without tiles.
Both run on `PixelTransformer`: rows made of the latent's places and of a few
registers go through the blocks and come out as patches of pixels. They differ
in which rows attend which, what an `AttentionPlan` says. In the released one,
`TiledDecoder`, of videos and of pictures, the rows of a tile of a clip attend
each other, and tiles and clips overlap. In `WindowedDecoder` a place attends its
window of 5 latent frames by 16 x 16 places, which every other block shifts.
The decoder orders the rows so that a window is a few runs of them in every
block and none ever moves. A block computes 5 latent frames at a time and keeps
the queries, keys and values of those that a window can reach, so that beside
the rows themselves 5 seconds at 1344x768 take 1.2 GB of working memory in place
of 4.6 GB. The latent's last frame fills up the last 5, without which a video's
last frames come out damaged.

### Diffusion kernels

A generation computes on thousands of rows
at once, so its kernels (`kernels/diffusion/`) are bound by the GPU's matrix units rather than by
memory, and are cut for them: `projection.metal` holds a tile of 64 rows and
128 outputs in the registers of four simdgroups and writes it through one of
four epilogues (a gated residual, heads normalized and rotated, a SwiGLU, or
the sums alone, in fp32 or bf16), so nothing between a product and its use goes
through memory. `attention_int8.metal` computes scores, probabilities and sums in
int8. Keys and values are taken from their mean, which changes no probability,
queries and keys are rotated like activations, and a row's probabilities are
cut to their codes from a running total, so that its many small ones count by
their sum. Over more than 131,000 keys the codes end below 254, at 110 over
300,000, so that no sum passes an int however a row attends. The denoiser's
blocks alone run it, and of them those that [attend in int8](#what-a-block-attends-in): the text
encoder and the refiner attend over fewer rows, through `ops/DenseAttention.hpp`
in bf16, whose heads may share keys. Rows that come out the same at every step,
as a prompt's do where nothing in it depends on the noise, need to run only once:
`KeyCodes` keeps their keys and values, at 256 bytes a row and head, for the rows
after them to attend. These are a dispatch of their own, with a mean, scales and
a greatest score of their own, so that a key among them that takes nearly all of
a row leaves the rows' own keys their codes; in one dispatch the kernel took
1.6 times as long. 4,096 rows of 32 heads take 6.7 ms on a 16-core M5 Pro, and
14.3 ms with 4,396 keys before them. The queries and keys of MiniMax's pixel
decoders have a mean square of 1, which bounds their scores, so that
`unit_attention.metal` needs no row's greatest score: it takes their
exponentials, in fp16, from one matrix product to the next without leaving the
registers. Two tables, of runs of queries and of the runs of keys each attends,
tell it which rows attend which. These kernels, the projections and the codecs'
convolutions rely on how the GPU lays out a tile in registers, one way with
matrix units (M5 on) and another without (`kernels/diffusion/tiles.h`); each
kernel is compiled for its GPU's, which `diffusion_layout` checks before a
generation.

Ideogram's heads have 256 dimensions, and all these tiles 128. Such a head lies as
two planes of 128, each in the place of a head (`headPlanes`). A row's scores by a
key are the sum of what the planes give, so an attention kernel runs its tile over
the keys of one plane and of the other, makes one set of probabilities of both, and
runs it over the values of each: as many products as two heads of 128 take, and
half as many probabilities. All else of int8 attention, the scales, means and
rotations, takes a plane for a head. The projection leaves the planes of queries
and keys as they are, since a head's size is known only once both are there, and
`diffusion_wide_heads` normalizes and rotates them, dimension i with 128 + i.

`attention_bf16.metal` attends in bf16 what is not to round to int8: queries,
keys and values as the heads hold them, over both runs of keys in one dispatch.
Scores and sums are fp32, and a row's probabilities fp16, relative to a power of
two that rises with the row's greatest score, so that no sum over the 37,000 keys
of a long video loses more than the bf16 of the output does: against fp64 a row
is off by what the nearest bf16 is off. The matrix units make half as many
products of bf16 a second as of int8, 26 T on a 32-core M5 Max. With a video's
14,865 rows the kernel reaches 95% of that, since exponentials and totals are done
while the matrix units are at other rows' products, and what remains is waiting
for keys and values: four simdgroups go through them side by side, each finding in
the core's cache what another has read. 56 heads of these rows take 127 ms there,
against 73 in int8, and 4,096 rows of 32 heads 5.6 ms, against 3.4.

### What a block attends in

What a block attends in is its own (`BlockSource::attentionArithmetic`).
Comfy-Org's files mark the blocks to attend in int8 with a tensor of JSON,
`.comfy_attention.config` of the module that holds a block's queries, that names
the method `comfy_kitchen_int8`: all of MiniMax-H3-Image's, none of MiniMax-H3's,
all but the first of Qwen-Image-2.1 Turbo's, and of Ideogram 4.6's 34 all but the
23rd to 25th and the last four, whose tensor holds an empty list.
`chooseAttention` reads the marks. A block without one attends in bf16, and so does
one whose mark names another method. `--attention-activations bf16` has none attend in
int8, and `int8` those that are marked, or all of a file that marks none. `SelfAttention` is of either
arithmetic, the keys kept for a block's later rows are of the block's own, and a
workspace that blocks of both share has room for both. The Neural Engine's share
is timed on the blocks that attend as most do, and kept apart for each arithmetic
of those, as it is another beside a slower GPU. A generation says on stderr how
many blocks attend in which.

A GPU without matrix units (M3 and M4) multiplies int8 no faster than bf16, both
on the pipe that computes in fp32, so there every block attends in bf16.
`attention_alu.metal` attends queries, keys and values as they are, over both runs
of keys in one dispatch, and keeps the pipe for fp16 at work as well: one
simdgroup computes scores and probabilities while another adds up the values by
those of the tile before. 4,096 rows of 32 heads over 4,156 keys take a 10-core M4
71 ms so, and took 94 in int8, and come out closer to the reference.

In bf16 `KeyCodes` keeps 512 bytes a row and head, and a block's hidden rows take
the memory of its attention's output and not that of its heads, which the rows
beside the Neural Engine's next run have yet to attend.

### Sparse attention of videos

The attention of a video's rows over each other grows with
the square of their number: of a block of 5 seconds at 1344x768 it is about
three quarters of the time in bf16. With `--sparse-attention` the steps after
the first fifth run it as Spark-Attn does
([Spark-H3](https://arxiv.org/abs/2611.24256)), without any training: a block of
64 queries attends row by row a fifth of the video's keys, the blocks of 32 that
hold the most of its mean query's attention, and each other block by a summary,
whose key, value and weight are exact for the head's mean query. The text, the
sound and what the video is made from are attended whole, and attend all.
Spark-Attn also attends the first block of the model whole, which brought two
videos no closer to those of dense attention.

What a block is made of decides how much a fifth holds. Spark-Attn sorts the
rows by their keys, on the CPU, 100 ms a block; `SparseAttention` gives each head
the better of two fixed orders, the video's own and one through time, place after
place, as heads look either along the frames or at one place of them
([Sparse VideoGen](https://arxiv.org/abs/2502.01776)). A sample of the head's
queries tells which holds more, at every block and step anew. On 44 heads of
seven blocks, recorded from real videos, the output was off by 0.067 of its size
on the mean, in Spark-Attn's order by 0.087, and by 0.125 with the blocks, means
and threshold of [Sol-Attn](https://arxiv.org/abs/2607.24027). Another order for
the queries than for the keys, summaries that the block's own mean query weighs
([GlanceAttn](https://arxiv.org/abs/2612.08952)) and a threshold in place of a
fixed share gave a tenth or less, for more time.

It computes in what the block attends in. Rows that a head takes one after another
have to lie so: in int8 the codes are made at the places of the head's order, and in
bf16 `diffusion_sparse_places` moves the queries, keys and values there, each tensor
to where the one before it lay, through memory that the attention's output and the
hidden rows need anyway. From there `diffusion_sparse_attention_bf16` goes through its
tiles of keys as `attention_bf16.metal` does (`kernels/diffusion/bf16.h`), on a GPU
without matrix units too. In bf16 a row comes out within the rounding of its output of
what the method defines in fp64.

Over the 37,774 rows of 5 seconds at 1344x768 the attention takes a 16-core M5
Pro 500 ms in place of 1,700, and a whole block 1.1 s in place of 2.3; over the
14,865 rows of 832x480 94 ms in place of 270, and a block 330 in place of 510.
In int8 it takes 310 in place of 970 over the 37,774 rows; there the codes end below
254 over more than 66,000 keys, which may all push a sum one way. A video of more
than 131,072 rows (`SparseAttention::takes`) is attended densely, and a generation
says so on stderr, or how many of its steps attend sparsely. As the attention of all
rows is there before the first of them go on, the Neural Engine's share is found anew
for such steps.

### The Neural Engine's share

`AneBlock` has the Neural Engine compute a part
of each of the denoiser's blocks while the GPU computes the rest: int8
projections, a run of up to 1,024 rows at a time, through the block's heads, its
attention's output or its whole feed-forward half. Attention, of which every row
needs every other, and all outside the denoiser stay on the GPU. The GPU makes
the int8 rows of a run as it makes its own, and raises a shared event
(`ane::Handoff`). The Neural Engine multiplies them, adds the update of an
adapter, and raises the event in turn, while the GPU is at other rows; the GPU
then puts the sums where its own go, through the same epilogues. `AneProgram`
writes the functions as text, a stage each, and macOS compiles them once. A
function works through its run 256 rows at a time, each from the rows to the
sums, which go to a surface of their own: that takes the Neural Engine of an M4
or an M5 an eighth less time than all rows at once, or less still. The functions
take the weights as inputs, in the memory that `BlockStack` reads them into, so
nothing is copied, no block needs a program of its own, and the engine's memory
grows by the runs' rows and sums alone, about 0.2 GB; macOS holds 0.05 to 0.3 GB
more for the program. A block binds its weights once for all of its runs: macOS 26
holds 512 surfaces of the evaluations that wait for the GPU, and refuses the next
one. The sums are fp16. On a synthetic block with the Neural
Engine's share the updates are off an fp32 reference's by 0.026 at most, and by
0.023 on the GPU alone. In rows as small as Ideogram's, or those of Z-Image's later
blocks, two things would spoil its feed-forward half. The Neural Engine's own SiLU is off by
about 0.005 whatever the gate, so a gate is g/2 (1 + tanh(g/2)), as in a
language model's program (`ops/AneFfn.cpp`). And the products of gates and
values fall below what fp16 holds, so neither has its row's scale, which goes
with the row to the GPU instead. The 26th block's was 2.4% off with that SiLU,
and is 1.1% off without it, which is what int8 alone costs.

The GPU's rows beside a run, and a prompt's before the first, may take it longer
than the 5 s that Metal gives a wait ([Host steps](#host-steps)): on a 10-core
M4 the first block of an edit of five images at 2048x2048 failed so. So a host
step comes before the wait, which is then committed once its run has begun, and
the GPU computes its rows beside that step. An M4's Neural Engine, on macOS 26,
gives a run's rows 10 s of its own, after which the run fails; an M5 Pro's, on
macOS 27, gave them 12 s.

How much it takes (`AneShare`) is what makes a block fastest, by the clock:
nothing here knows a chip or its rates. The first time that a Mac makes a size,
the blocks find it out (`ShareSearch`). Every other block runs with a share to
time, and those between with the fastest so far, as a block is encoded before the
time of the one ahead of it is known. Nothing runs twice for it. A block gets
faster with each run that the Neural Engine takes, up to where the GPU waits for
it, so the best of 21 counts is found in seven timings: first of the feed-forward
halves, then whether with the attention's output, and then of the heads. Counts
far apart are compared first, as the clock's noise blurs a small difference. Other
work on the Mac blurs a great one too, so the blocks time them all anew, beginning
with the share they found, until the one they began with takes no more than a tenth
longer than the fastest. A Neural Engine that has worked for half a minute slows
down, on an M5 Pro by up to a third: where blocks come to take a tenth longer than
when their share was found, they find another. The first step of Qwen-Image-2.1
computes the prompt as well, so the second starts over with the share found by
then. The blocks that refine Z-Image's output have fewer rows than those after
them: the GPU runs them alone, and their times count for no share.

As the generation ends the Mac keeps the share, for the program and macOS and for
as many runs of rows, unless the search has yet to finish. Where the GPU by itself
came to take longer on the way, as a hot one does, that is the share from before.
Later generations take it as it is, so that a seed then gives the same output each
time. A share that was found while the GPU had other work is too large without
that. So the Mac keeps with it the time that a block took on the GPU alone, and one
block of a later generation, the first that computes no prompt, runs there alone
too: where it takes a tenth less than was kept, the blocks find the share anew. So
they do where a new Splash has faster kernels. That block costs a thousandth of a
generation on an M5 Pro, and about a hundredth on a 10-core M4.

macOS compiles the program in 2 to 5 seconds: for a new Splash or macOS, for other
adapters, and where it has let go of it since. With LoRAs whose ranks differ from
block to block it takes longer, about 8 for those of Qwen-Image-2.1 in 4 steps. The
GPU runs the blocks alone until then, so what a seed gives differs in detail from
what it gives with the program at hand. One that macOS has compiled before is there
20 ms after a sequence of its size is held, and the first step waits up to a quarter
of a second for that. Where a generation ends before, macOS
compiles on. One that starts meanwhile waits for that program, as asking for it
again would have macOS compile it twice: a file beside its source tells of the
compilation (`ane::Program`).

A run has 1,024 rows, 512 or 256: as many as are at most a third of the block's, and
never fewer than 256 (`AneBlock::runRows`). A larger one takes the Neural Engine less
time a row, but where it is as good as half a small picture the GPU would wait for it,
and the search left all to the GPU. Each size has a program and memory of its own,
made as the first blocks of that size come. On a 16-core M5 Pro a step of
Qwen-Image-2.1 takes 0.31 s so in place of 0.35 at 512x512, 0.54 in place of 0.60 at
640x640 and 0.77 in place of 0.87 at 768x768, and MiniMax-H3-Image's picture of
1024x1024, whose patches are twice as wide, 4 to 10% less. An M6, whose Neural Engine
is slower beside its GPU at these sizes, takes as long as before.

What is gained is less for a larger output: attention, which stays on the GPU,
grows with the square of the rows. On a 16-core M5 Pro a block of a video at
832x480 takes 14% less time, and one at 1344x768 5% less. Beside a larger GPU it
is less too: with the 32 cores of an M5 Max a block of 16,384 rows takes 7% less
time, and one of 4,096 is fastest on the GPU alone. All these are of blocks that
attend in int8. In bf16, a video's default, attention is more of a block.

An M3's Neural Engine compiles no dimension past 16,384
([Neural Engine prefill](#neural-engine-prefill)). Where it refuses the heads of
MiniMax's blocks, 21,504 wide, the program is compiled without them; the Mac keeps
how often in a row, and after the second refusal they are not asked for again. A
run that fails, or a sum that is not finite, which the epilogues look for, leaves
the step's output unused: the step runs again on the GPU alone, and so do those
after it, with a warning. `--disable-ane` leaves the Neural Engine out from the
start.

### The pixel encoder

The pixel encoder of MiniMax's models (`TiledEncoder`, which
`PixelEncoder::load` tells from the file, as the decoders are told apart) is
convolutions of 3 x 3 x 3 taps over a picture, or over a video in clips of 17
frames. A frame sees the two before it in its clip and
zeros before the first, so that no clip needs another, a picture is a clip of
one frame, and a video's last clip is encoded with the frames it has.
`convolution.metal` makes four lines of an image at once by Winograd's F(4, 3):
6 matrix products, over sums of the lines the four see, in place of the 12 of
three taps a line. The sums are fp16, as the values would be, and are chosen to
keep their rounding small: a latent differs from an fp32 reference's by 0.03 to
0.15% of its size, and by up to 0.6% for a white picture, where fp16 without
Winograd costs 0.5%. The four lines stay in the registers of the threadgroup
that multiplies them until it has added them to the residual and summed them for
the next group norm. A clip of a tile of 256 x 256 pixels, 4.2 T products
without Winograd, takes 0.25 s on a 16-core M5 Pro, 5 s of 832 x 480 pixels 21
s, and a picture of that size 0.12 s. The latent is drawn from the distribution
that the encoder gives, as the release draws it: once the tiles are blended, and
with the noise of one seed for every input.

### Codecs for ComfyUI

`Autoencoder` takes one latent and gives its pixels,
or the other way round, in fp32 and never by way of bytes, for programs that
have both as ComfyUI does. The codecs are those of a generation. Where ComfyUI
normalizes a latent outside its autoencoder, Qwen-Image's and FLUX.1's, this one
takes and gives it as the autoencoder has it, and FLUX.1's in the autoencoder's
own places of 8 x 8 pixels, whose sides may be odd. A latent of MiniMax's video
model is then the mean and not drawn, and only one of its picture model is drawn;
a video that does not have 17 n + 5 frames is cut or repeats its last one; and a
video of one latent frame decodes as the first of five. Sol-H3-VAE's last segment
is filled up here as in a generation, where ComfyUI's attends fewer places, so
the last frames of a video are others than ComfyUI's: by 0.015 of 1 (RMS) in a
small one, where the first ones are 0.002 off.

### Transparent pictures

The autoencoder of Qwen-Image-2.1 (`RgbaCodec`) has an
alpha beside the three colors, and is convolutions both ways, on the same
kernels: five levels of residual blocks, of up to 1152 channels, each with half
or twice the lines and columns of the one before. It surrounds an image with
zeros and normalizes each pixel by its own size, so that nothing sees the whole
picture but the attention of the smallest level's places (`ImageAttention`). The
decoder's three largest levels therefore run in bands of lines. Each has as many
lines more as its convolutions get wrong at a cut edge, and what is left is what
the whole picture would give. On a 16-core M5 Pro a picture of 1024 x 1024
pixels takes 0.7 s to decode and up to 2.4 GB, with the weights read, and one of
2048 x 2048 3.3 s and 3.2 GB. The encoder runs whole: the frontend brings every
given picture to about 1024 x 1024 pixels, which take it 0.2 s and 2 GB. A value
of an opaque picture is off an fp32 reference's by more than 1 of 255 once in a
million, and one of a transparent picture, mostly where it is not seen, twice in
a thousand. Where a picture is transparent the values inside the decoder reach 4
million, which fp16 does not hold, so the sums of lines that nothing normalizes
are made of a 1024th of them. An opaque picture comes out with an alpha of 252
to 255, and is written without one.

### FLUX's autoencoders

FLUX's autoencoders (`FluxCodec`), FLUX.1's, which Z-Image uses, and
FLUX.2's, which Ideogram does, are convolutions both ways too, in four levels of
128 to 512 channels. A file names their modules as released or as diffusers does,
and FLUX.2's maps between the codecs and the latent by themselves or within the
codec. The loader tells which, and refuses a file with a tensor that no part
reads. The autoencoder's own latent has 16 or 32
channels for 8 x 8 pixels; the engine takes 2 x 2 places of it as one of 64 or
128 channels, so that a place stands for 16 x 16 pixels in every model. What
normalizes a latent is one mean and one deviation for FLUX.1, and in the file for
FLUX.2; Ideogram's denoiser has statistics of its own, which turn into those
(`LatentStatistics.hpp`).

Groups of channels are normalized by their mean and deviation over the whole
image, so bands or tiles of a picture would each come out in another tone. Each
convolution runs over the whole image before the next instead, a range of lines
at a time, as many as 256 MB of points hold, and adds up what normalizes its
output as it goes. However many ranges there are, the picture is the same but for
rounding, by 1 of 255 at most. The images of the three larger levels are fp16, a
1024th of their values. They take 512 bytes a pixel of the picture in all, which
is what its last blocks need, though a level starts from twice the channels it
makes and from the images of the level before: these lie at the end of the
memory, and a range of lines is written only over lines that are read no more. A
picture of 1024 x 1024 pixels takes 1.3 GB to decode, one of 2048 x 2048 3.0 GB
and one of 4096 x 4096 10 GB. On a 16-core M5 Pro the first takes 0.4 s and the
second 1.9 s, and to encode them 0.24 s and 1.2 s. The places of the smallest
level attend one another, 1,024 at a time (`ImageAttention`), each part a command
of its own.

### Sound

Sound takes the CPU alone, in fp32, so that it can run beside the GPU's
work. `AudioDecoder` makes the samples of a latent and `AudioEncoder` the
latent of samples; `AudioConvolution` holds what both are made of, convolutions
over time with a snake activation before them, as matrix products that the
cores compute side by side.

### Previews

With `--preview`, `Preview` shows after each step the finished latent
that the step's velocity leads to. A tiny decoder, Kijai's [`taeh3`](https://huggingface.co/Kijai/MiniMax-H3-TAE) for videos
and `taeh3_image` for pictures, makes RGB of it, normalized as it is, and
`MediaWriter` a file of that. The decoder is a
[TAESD](https://github.com/madebyollin/taesd): 3 x 3 convolutions of 64 or 96
channels in stages, each at twice the size of the one before. It knows no time,
and of the four frames that a latent frame holds it shows the last. A preview is
at most 512 pixels a side: the enlargements that would make it larger are left
out, and the convolutions after them folded to give the means over 2 x 2 pixels
of what they gave, as close to the output as the means of a whole picture
(within 0.3 dB on five videos) for 0.6 of the work. Past an image's edges a
folded convolution reads the edges once more: the decoder was trained with zeros
there and makes up for them, but only at its own size, and a folded one that read
them gave the preview a dark rim. It runs on the CPU, with BLAS, beside the next
step: about 0.1 s for a picture of 416x240 on an M5 Pro, during which the GPU's
blocks take up to 4% longer, less than 1% of a step. On the GPU, with the pixel
encoder's convolutions, it would hold the next step back by 2%.

### Adapters

Adapters are updates of the same form as the weights they update, `down`
then `up`, each a projection. `loadAdapters` lays the ranks of every file side
by side, so a stack of adapters costs what one of their total rank does, and
the kernel of a projection adds the update to its sums before the epilogue. A
file's `.alpha` tensors scale it here; an alpha that diffusers states in the
metadata is part of the strength that the frontend asks for. In int8, what
`down` makes of a row has one scale, and so has a row of `up`, for the ranks of
all files. So the loader moves a file's scale between its two matrices until
both have the same RMS. Without that a LoRA of a small alpha, whose `.lora_B` is
large, is lost beside another file's and adds noise to that one's. The ranks that a
part of the outputs reads lie side by side, and zeros after them where another
block has more. The Neural Engine's program has a function for each layout, so the
updates of a stage come in two sizes at most. Qwen-Image-2.1's in 4 steps would
have 13 layouts, which take macOS 19 seconds to compile, and have 6, which take 8.
The zeros add 0.2% to the products of all blocks, and 1.5% to one block's at most;
with one size, blocks of fewer ranks took 2 to 4% longer. What the CPU
computes with in fp32, the layers around the blocks and in MiniMax's models and
Z-Image their modulation, takes its updates once, as they load, and so do the
blocks' norms, of which an adapter holds differences. An adapter can also go at
a strength of -1: Qwen-Image-2.1's for 4 steps was made for the base model,
which the Turbo is less the LoRA that made it so (`DISTILLATION`). A projection
may be several modules, one after another, or a file's modules parts of the
checkpoint's one, as in Qwen-Image-2.1's blocks. A file that updates anything
else is refused, by name.
An update at a strength of 0 is left out: a kernel that adds zeros rounds its sums
otherwise than one that adds nothing, and the output would be another.

## Host steps

A command can run CPU work between its GPU work. A host step
(`metal::EventStep`, `CommandGraph::host`) runs on one thread of the backend
after all GPU work before it, and the work after it starts once it returns. It
reads what the GPU wrote and writes shared buffers that the GPU reads next:
loading experts, staging table rows, resolving spilled K/V. These rules hold:

- A step must not call the backend, and it owns what it touches, as it may still
  run after its command was given up.
- A step that throws fails its command. Steps after a failed buffer are skipped.
- `then` is work that the GPU need not wait for, such as starting reads. It must
  not throw, since the command may already have completed.
- GPU work may run beside a step (`EventStep::beside`), such as the experts
  already in memory beside the load of the others. It must write nothing that
  the step reads, and must not use a cache line (128 bytes) that the step
  writes. The backend checks this at submission.

No Metal wait spans a host step, so a step may take longer than the 5 s after
which Metal fails a buffer whose wait is unmet. Only the command watchdog bounds
it, at 120 s without progress. Where macOS never returns a read, the failure
names the oldest read that is out (`runtime/ReadsInFlight.hpp`).

The wait for the Neural Engine is such a Metal wait, and Metal counts its 5 s
from when the queue reaches it. So the GPU work before it must be short. That is one
reason why a prompt's images are encoded in [commands of their own](#units-and-passes),
which complete before the prompt's is submitted.

A buffer that waits for the CPU starts 100 to 170 us after it could. For short
steps one GPU thread therefore spins until the CPU has finished, which keeps the
GPU awake at full clocks. The spin sees the CPU's write only through a memory
scope that Metal's public headers leave out
(`runtime/metal/kernels/host_step.metal`). It is therefore built into a library
of its own, `host-step.metallib`, and checked before its first use. Without it,
steps run with a warning and more delay. Committing the next buffer ahead,
behind an event that the CPU signals, saves almost nothing, because it pays the
same delay.

## Residency and KV extents

Metal must make memory resident before the GPU uses it. All buffers of the
backend lie in one residency set (`metal/Residency.hpp`), which keeps them wired
until the idle release and wires them again for the next command. That set is
never attached to a queue or a command buffer: Metal makes an attached set
resident before every command buffer, so each would wait for all of its memory.
Near the GPU's working set limit this made a streamed decode cycle up to 5.8
times longer. A command makes resident only what it uses:

- Buffers that a dispatch binds are resident for it.
- KV pages are reached through page tables, which hold GPU addresses. As a table
  is written it names the extents its entries reach
  (`PageStorage::writeEntries`), and an encoder that binds the table makes those
  resident. An extent that only the cache holds costs commands nothing.
- A dispatch can list buffers in an address table (`CommandGraph::addresses`).
  The backend writes their addresses as it encodes, so a buffer that was
  released and restored in between is found where it is now. Routed experts and
  the buffers of a batch's lanes are reached this way (`ops::laneTable`).

`make architecture-check` keeps GPU addresses out of all code but the backend
and the page storage.

### KV extents

KV pages of 32 tokens live in extents, Metal buffers of about 128 MiB, all of
one size in a pool. The size is the one that leaves the fewest of the budget's
pages unused (`Layout::extentPagesFor`). A larger budget can so get a size that
wastes more beside an image, but must never hold fewer tokens there than a
smaller one (`EngineMemoryPlan::residentTokensBeside`). An extent is allocated
when a page of it is needed. It stays allocated when its last page is free,
until a reclaim releases it between commands. The first extents, the runway, are
allocated at the start, and warm-up runs on them: 64 pages for up to four lanes,
and in proportion for more (`ExecutionLimits::runwayPages`).

An extent has a form for its life. A Full extent holds a region for each layer
and, for a block-sparse target, the plane of its index. An Index extent holds
only that plane, for pages whose K/V is on the SSD; on Qwen3.8-Flash-Next it is
17 times smaller. A page changes form by moving to an extent of the other form
(`KvPool::movePages`), and its references follow it.

A reclaim releases extents, not pages. It first gathers the free pages: when
those of a form cover the extent with the fewest pages in use, the pool copies
these out and releases it (`KvPool::compactExtent`). A page that a disk transfer
reads or writes stays where it is and pins its extent. The host's pass short of
critical pressure, a pool's growth and optional work leave one empty extent for the
next request, and a pool that spills always keeps an extent's worth of free Index
pages, because a page can only spill into one, also at the memory limit.

`/status` reports extents under `kv`. `allocated_bytes` is the high-water mark
of whole extents, not the bytes of the tokens held; the held pages times
`memory_plan.model.kv_page_bytes` give those.

## Admission and eviction

All memory of the engine is asked for on the engine's thread. `MemoryGovernor`
admits every allocation: it holds the engine's limit (`--max-memory`) and judges
what the Mac has left. A refused request asks `MemoryLedger`, which holds the
one rule for who gives memory up and in which order. The cache, the pools and
the lanes only offer what they could give (`VictimSource`). So a new consumer of
memory becomes an account or a pool of the ledger, never a rule of its own.

### Memory claims

Every allocation is made for a claim, whose class says why:

| Class | What it is for |
| --- | --- |
| `Floor` | What serving needs at all: the start's allocations, and the restore of the weights while requests wait |
| `InService` | A running request: its KV growth, the blocks it reads back, its replay point |
| `Start` | A request that wants a lane beside others |
| `Optional` | What the work can go without: checkpoints, KV beyond a prefill command's first boundary |
| `Growth` | A pool growing back toward its cap |
| `Host` | The control pass, on behalf of the rest of the Mac |

A claim either can wait for memory that transfers will return or needs it at
once. Claims are ranked by priority; then a request that has waited for memory
comes before every later one; then decode before prefill, more finished work
before less, and the earlier request (`ClaimRank`). Lanes yield in the reverse
order. So no request waits behind one sent after it, and two that each need most
of the memory do not take it from each other at every try.

A claim that waits holds what it lacks against all claims ranked below it, so
that memory which lands goes to the first in line. There is one exception: the
KV growth of a decoding lane goes ahead of prefills and starts of its priority,
because its stream stalls while it waits.

The host's rule weighs a claim against the Mac's spare memory, beyond a reserve
of 7% (2 to 7 GiB):

- An allocation that can be put off needs normal memory pressure and leaves 1
  GiB free. A pool's growth also leaves what the running lanes are projected to
  need.
- A request in service may go past both when nothing else meets its need, short
  of critical pressure, since waiting would stall work.
- A `Floor` claim also passes, as long as macOS could make room by swapping.
  That fails beside another GPU program, whose memory is wired.
- Critical pressure refuses everything, except an allocation no larger than what
  the same work has just given back (`MemoryGovernor::Scope`).

macOS shows released Metal memory up to 0.4 s late. What was given back counts
as returned until the counters show it, so nothing is paid for twice.

### Memory rules

Every claim that lacks memory walks one order (`MemoryLedger::Order`), cheapest
loss first. It skips what its rights do not cover:

1. Idle state buffers beyond those of the next lane. After 10 s without a
   request these go back by themselves.
2. Expert chunks that were only lent to the store, then cached units that free
   memory at once.
3. Caches that the model rebuilds when it needs them, such as image rows and the
   vision scratch.
4. Cached units that must first be written to the SSD cache.
5. The command between its passes, then pages of spilling lanes that have a
   copy, then the claimant's own conversion to spilling.
6. Chunks of the expert store and of the hot block cache above their floors, and
   the memory of the mixers' Neural Engine split (`AneSplitPool`).
7. What another request uses.
8. The state buffers kept for the next lane.

`takeRights` derives a claim's rights from its class, its timing and the
pressure, and is the only place that does. In short: a running request that can
wait may go through the whole order; a start takes caches and, of step 5, copied
pages of lanes of its priority or below; growth takes only cache that frees at
once; optional work never waits for a write; and no claim of a request takes
from a lane of a higher priority.

The ledger first adds up the most that the order could give, and takes nothing
if that does not cover the need, as a partial take would cost without helping.
If it does, units go one at a time until the need is met. Once a unit has to
wait for a transfer, nothing past step 4 is taken. A lone lane whose refusal
would end it takes what there is regardless. When no lane of a command can grow,
the lowest in rank is suspended. A lane alone fails with `capacity_exhausted`
when nothing is left that could return memory.

A need can be for pages of a form or for state buffers instead of bytes. Such a
need is met in place: the units it takes leave their pages in the pool, and no
extent is released that the claim would only allocate again.

#### The cache's order

Within the cache, one order decides (`Cache::phaseAfter`):

1. Checkpoints that no running lane needs, oldest first: they save the least.
2. KV that no state restores through: it saves no prefill.
3. History that can leave without a write. A state is history once a later
   request went on from a deeper one, unless another conversation parts from the
   chain below it.
4. With [sliding windows](#sliding-windows), the window units that only states
   hold.
5. Window units of points on the SSD, which first need a write.
6. Everything else by last use: first what keeps a copy on the SSD, then the
   running lanes' own recovery points, then what would be lost.
7. What requests in service use. Only their own claims and critical pressure
   reach this.

Two things are kept from some claims because they are sure to be used again: the
newest state, from which the next turn resumes, and the chains that queued
requests will restore. A pool's growth and the host's ordinary pass leave both
alone. Once the weights are released for idleness, the host's pass takes the
whole cache, as the next turn waits longer for the weights than for a restore
from the SSD.

The count and the take read the same walk, so a count never promises more than
the take gives. Tests assert this (`Cache::checkAnswers`), and `/status` counts
the misses in production (`memory_governor.count_checks`).

#### The host's passes

Between commands the control pass looks at the Mac
(`MemoryGovernor::controlPass`). If the 1 GiB margin is short, it reclaims up to
the shortfall by the same order, once a second at most, as the counters need
that long to settle. macOS's warning alone takes nothing; it holds back starts
and growth. Under critical pressure the pass goes through the whole order but
waits for no write: K/V that states still need stays where an SSD cache takes
writes and has no copy of it yet.

#### Starts

A start is priced at its prompt plus up to 4,096 tokens of output. Beside other
lanes it must find its KV, its state buffers and the projected growth of all
lanes in what a `Start` claim may take, else it waits. A start that will spill
also commits room in the SSD cache for its KV. When the first start is refused,
the starts behind it are not tried, so that freed memory reaches the first;
`admission.held_behind_refusal` counts them. A refusal by the SSD cache's quota
holds back only those that need some of it.

When only the Mac refuses a new state buffer, a start may pay for it at once
(`Engine::startExchange`). What it can release immediately must cover the
buffer, the Mac's whole shortfall and the growth of all lanes; otherwise it
takes nothing, and only starts the writes that would make it possible later.
Dropping unwritten cache instead cost conversations between two turns their
newest KV.

A prompt alone that hits the limit goes on in smaller commands where its writes
give memory back (its images' rows, or KV that spills); any other fails there.

#### KV that spills

On a target with [KV on the SSD](server.md#kv-on-the-ssd), a request runs
Resident, with its KV in memory, or as Spill, writing each finished page to the
SSD cache. A start runs Resident where its KV fits (`Engine::placement`). A
Resident lane whose growth is refused converts itself to Spill if its copied
pages would then free enough. No other claim converts a lane.

A Spill lane still keeps its pages Full and decodes from memory. Only when a
claim reaches step 5 do its oldest copied pages move to Index form
(`Cache::releasePages`). That is worth it only if whole Full extents come free,
more than the lane's new need for reads (its floor of the hot block cache, or
staging). Pages shared by several lanes move only if all of these are released,
and never while a Resident start restores through them. `--kv-spill always`
moves pages as soon as their copies land.

#### The memory plan

`runtime/engine/StreamedMemoryPlan.cpp` divides the budget before the load. The
routed experts load whole only if the budget also holds the KV of 64K tokens (or
of `--max-context`), all floors and the PLE table's share; otherwise they stream
through what these leave. A larger budget therefore never serves a shorter
context.

A token table (`QwenTargetDimensions::streamsTokenTable`: Mistral 5) streams through
4,096 rows, at a host step a decode cycle, and loads once the experts are whole and the
KV of the model's whole window fits beside it, so that here too a larger budget never
serves a shorter context. A store of four or more expert sizes may hold fewer
slots of a size than a layer has experts: what a long chunk lacks passes through the
staging as guests, slots that only that load names.

The expert store's floor is 85% of its slots, or all of them where the KV can
spill instead, as each chunk it gives up costs SSD reads for the rest of the
run. Meanwhile the store borrows memory that waits for another use: the floors
that only spilling requests need, whose chunks any claim takes back first, and
the vision tower's, until the first image.

A pool grows back one unit at a time, after 30 s in which no request went short:
chunks that came back sooner went to the next claim, and each round costs their
refill. A lent chunk also waits until the Mac has not been short for five
minutes.

The mixers' split is a pool of one unit. Without it the GPU runs the prompt alone, so
it costs less than a request that waits for another's whole prompt: on a 32 GB M1 Pro a
short request beside one of 24,500 tokens waited up to 31 s for 162 MiB while the split
held 450. The programs stay compiled, so it is back in 0.1 s once memory allows.

A group of prompt chunks runs the experts of each two together, which reads a layer's
experts and pads its last tiles once for both. The scratch for it comes out of the room of
states and K/V where that is large (`ModelMemoryPlan::joinExperts`), never at the price
of a request that runs at once.

### Suspension and promotion

A lane that yields keeps its place: suspended requests resume before new work of
their priority or below, one at a time. Each goes on from its latest state: its
prompt's replay point or, once its reply is 2,048 tokens past that, the reply's
newest state. When all lanes are taken, a new request of a higher priority
suspends the lowest-ranked lane.

Strict priority would starve lower priorities, so a request that has waited 10 s
behind higher ones rises one level (`Scheduler::promoteStarved`) until a command
does work for it. A `normal` request beside steady `foreground` work thus
commits prompt rows or a token at least every 10 s plus two commands, and a
`background` one every 20 s plus two, given a lane and memory. A promotion buys
one command, and while a request with a higher priority of its own waits to
prefill, only a chunk. It changes scheduling alone: the ledger and the choice of
who yields go by the original priority.

The log has a line for each decision that waits, falls short or takes something
from step 5 on, and `/status` shows waiting claims and accounts under
`memory_governor`.

## Replay points and checkpoints

KV can be cut at any page, but a recurrent state exists only where it was
captured, and so do the draft's context and the inputs of convolutions. A
request can therefore resume only at a boundary with a cached state. The engine
captures these:

- The replay point: the last whole page before the generation prompt, the text
  that the chat template adds to open the reply. The next turn may render that
  text otherwise.
- The head: the end of the system prompt and tools, for every conversation that
  shares them.
- Checkpoints every 4,096 tokens of a long prefill. Each replaces the last one,
  once it is published, so a command that fails leaves the lane something to
  resume from. The last ones below the replay point and below the head stay
  cached, for prompts that differ just before those.
- Junctions, where a later request parts from a cached chain.
- The reply's states, one at each whole page while it decodes, each replacing
  the last.

A follow-up resumes from the deepest state on the chain that its prompt shares.
A request whose prefix another one is about to compute waits for that one's
state, without a lane or memory. Higher-priority work never waits for a lower
one.

The replay point is in use until its request ends, and so is the KV that it
restores through. Then it becomes the cache's newest state. A prefill command
reserves the buffers of the states it will reach before it runs. If they are
refused, the replay point can take the buffers of the lane's checkpoint once the
command has completed. A checkpoint does without.

### Replies

Only clients that send a reply back token for token can use its states. The
cache therefore treats these as opportunistic: they go first and are never
written to the SSD. When a prompt renders an earlier reply back
(`CacheLookup::rendersReply`), the engine keeps the last state of that
conversation's next reply like a replay point. Each conversation is judged by
its own chain.

A client may send a tool call back in other words than the model wrote it. The
reply's last state before its first call therefore stays as a spare until a
later prompt goes on past it. The first refused claim drops the spares.

A turn that resumes from a reply's state computes on what decode wrote, not on
what a prefill of the same text would give. GDN states differ slightly between
the two: the next token's KL is up to 3e-3 on Qwen3.6-35B-A3B and 1.4e-2 on
Qwen4-35B-A3B. `model-runtime-oracle` holds them to twice the largest that was
measured.

### What a state holds

- The recurrent state of the GDN and delta product layers, as int8 codes with a scale
  for each 32 values of a row (`ops::StateCodec`): 38 MiB on Qwen3.8-27B instead of 144, at
  an error of 0.8 to 0.9%. It is encoded once at capture and decoded once at
  restore. A scale for each column instead would span rows of very different
  size, with 2.4 times the error.
- The convolutions' last input rows, and on the Qwen4 families the PLE history
  and the indexer's pending keys, as the lane holds them.
- The draft's context: 2,048 rows in 4-bit codes, 5.6 MiB on the 27B, from which
  the draft computes its K/V again in the request's first chunk. The K/V itself
  takes 40 MiB.

A state is captured at a row inside a prefill chunk or a decode step. In a
chunk, each layer stops at the row, stores its part and goes on. In decode, the
rows before the page are folded into a cached cell (`ops::GDN::addFold`), and
the state counts only if the lane accepted those rows. Cached states and lanes
use separate pools of buffers, so evicting a state never frees a lane's.

### History

As a conversation grows, its older states become history. Under memory pressure
only some of these are written to the SSD cache: the first of a chain, then one
for every 8,192 tokens (`--cache-history-spacing`). Going back in a conversation
then costs at most about that much prefill, as long as the SSD cache has room
and takes writes.

## Prefill and decode scheduling

One command runs at a time, a prefill or a decode cycle, and `Scheduler::next`
chooses it. The scheduler prices prefill commands by a line fitted to the latest
ones: a fixed part, a part for each row and a part for each query-key pair
(`PrefillCost`).

### Decode cycles

A cycle is one command in two parts. The draft's part goes to the GPU as soon as
it is encoded, and the target's part is encoded while the draft runs, so it must
not write anything that the draft reads. A cycle also leaves the next cycle's
draft layers on the GPU, the tail, which run while the host takes the results
and plans. The next cycle continues the tail only if the same requests decode
from where it assumed; otherwise the command waits for it and drafts anew. The
outputs are the same either way. Without the tail the GPU would stand idle for
about 0.3 ms between two cycles. Where the target's token table streams there is none:
the host stages the draft's rows once it has read the results.

Greedy, sampled and constrained lanes share cycles. For constrained lanes the
server computes token masks while the GPU runs the target, and only the token
selection waits for them. The engine sends a lane's rows as their tree, and the
grammar walks it on copies of its matcher, never backwards: LLGuidance before
1.10.0 can give a wrong mask after a rollback. A server that does not answer
within 5 s fails that request with `mask_timeout`.

While a prefill waits, a cycle takes only as many rows as fit into the decode
gap G (`--decode-gap`, 500 ms) at the measured costs. Cycles without a measured
cost take no such bound.

### The rows of a step

The draft proposes a block of eight rows for each lane, or of sixteen for a Muse
Glimmer lane alone in its step on Apple10 and Apple11. Its selector grows each
lane's candidates into a tree (`draft_select_tree`), best first by the estimate
that the target accepts a row's path. The estimates come from a model of the
draft's probability and the row's depth (`VerifyBudget`), one for greedy lanes
and one for sampled ones, which the engine refits to what the target accepted.

The host adds what it knows without the draft: the tokens that a grammar forces
next, or those that followed the latest earlier occurrence of the lane's last
tokens (`LookupIndex`). Where such copies fill the rows at a chance of 0.9 or
more, the cycle runs no draft.

Under `--verify-rows auto` the host chooses the number of rows before the cycle
runs:

- Normally `StepCosts` takes the step with the most expected accepted tokens for
  its cost. A start measures the cost of each class of steps that run the same
  kernels, and later starts take it back. Serving only adds what a long history
  costs.
- Where experts stream, a row's cost depends on what the store holds, which no
  start can measure. `CostLine` fits the time of the cycles served to their rows
  instead, and the GPU verifies the rows whose chance is worth their time.

`--verify-rows all` takes up to eight rows a lane in every step, whatever was
served before.

A sampled lane's token is a function of the seed, its position and the tokens
before it (`metal/abi/Sampling.h`). So no draft changes what is drawn, and the
draft may read the same noise to propose the very token that will be drawn.

A Qwen draft proposes from a part of the vocabulary while the lane's last 64
tokens lie in it (`DFlashDraft::proposesFrom`), which spares its pass over the
head 40 to 61% of the rows. The target verifies over the whole vocabulary.

### Which prompt leads

Within the most urgent priority the prompt with the fewest rows left leads. To
keep long prompts from waiting forever, a request that later arrivals have
overtaken for long enough becomes overdue and leads, the oldest first. "Long
enough" is the larger of two times, for each of up to seven other lanes: a unit
of G with the decode it owes, or the rest of the request's own prefill, and at
most two minutes. The time of turns counts, with their decode cycles and image
units, not their number.

Overdue long prompts may take at most 35% of prefill time from prompts that
would lead otherwise (`SchedulerConfig::longPromptShare`). With one lane,
prompts start in order of arrival.

Admission starts a prompt only if the next command serves it, and the prompt is
overdue, leads the command, ends in it, or joins only prompts that end in it. A
lane that waits for its turn would hold memory for nothing.

### Units and passes

While others decode, a prompt runs in units that each take at most G:

- Usually a unit is a command of as many rows as fit into G, but at least 512,
  or the least that the Neural Engine split takes. Each command has a fixed
  cost, so smaller units would slow the prompt more than they help the streams.
- Where a command must read much from the SSD whatever its rows, as with
  streamed experts or a spilled history, up to four chunks run as a group, which
  reads everything once. The group runs in passes over the layers, each about G
  long at most and of no more layers than have command buffers for their experts'
  loads, and decode cycles run between them. Only the last pass commits rows.
  Where rows of a streamed PLE table are still on the SSD, the first passes
  leave room for their reads.

The images whose rows a unit would read are encoded before it, in image units
(`BatchPlan::images`, `Model::encodeImages`) of as many of a tower's blocks as fit in G.
A unit consumes no rows and owes the decoding lanes their share as any other. The
prefill is planned anew after each, first without the lanes that await images: a prompt
that ends in one command or has fewer rows left runs then, also one that arrives meanwhile,
unless its priority is lower. One such command runs between two units. Where it takes longer
than the units before it, further units make that up first, so that prompts delay an image
by its own time and one command at most. A longer prompt waits, as it does for the image
prompt's rows. A prompt whose image is encoded in part leads its priority until the image
ends, and others with images start after it, as another image would take its place in the
encoder's scratch and it would begin anew. The blocks give the same bits in one unit or in
several.

A lone prompt whose PLE rows are on the SSD may also lead with its first rows:
they run the next layers alone while the others' rows are read (`PrefillLead`).
As this follows the SSD's time, `--verify-rows all` allows no lead.

A command between its passes is given up if a prompt of a higher priority is
ready, or if one of its lanes must yield. Its work is lost and runs again later.
Prompts of the same priority wait for its end.

Other prompts join a command that has room for them if that spares them a
command of their own. A lane that reads spilled history limits who can join. A
command cuts a prompt only at whole tiles of 8 rows, so that a prompt's rows
share their attention lists with the same rows whatever runs beside it. The
halves of the Neural Engine split are the exception.

### Decode's share

A prefill unit owes the decoding lanes `--decode-share` (0.5) times its own time
before the next unit runs. So under a backlog of both, decode takes about a
third of the time, and more where a cycle is longer than what it is owed. The
share moves latency between streams and first tokens; it caps no throughput. A
stream then waits at most about G and one cycle between two tokens beside a
prompt. `metrics.decode_gap_causes` counts the longer waits by cause.

If a decoding lane was left out of a cycle because its memory is still landing,
the next unit waits for it, at most as long as the last unit took.

### GPU share

`--gpu-share` and `POST /v1/gpu-share` make a loud Mac quieter. At a share of P
percent, each command owes a pause of its duration times (100 / P - 1), and the
engine pays once 50 ms are owed. A pause after every command would fall short of
the share, since each ends about 2 ms late and the GPU starts slower after it. A
command's time runs from its plan to its end, and neither pauses nor the idle
time before a command enter the cost samples. An idle engine pays its debt and
earns no credit. A new share starts from nothing owed.

The GPU's power follows the share, and the tokens stay the same. Shares below 50
are refused: they buy little, as commands run slower after long pauses, and 50
already halves the power.

### Resource waits

A request that waits for memory or for the SSD cache's quota fails with
`resource_timeout` after 30 s without progress. The limit starts again whenever
a lane works that was submitted before it, or that was admitted before the
refusal and holds what it needs, because such a lane may still give it back
(`Engine::tick`). The request's own deadline applies throughout.
`admission.stalled_wait_ms` shows how far into its limit the furthest request
is.

A request that cannot fit even alone, with the cache gone and the expert store
at its floor, fails with `capacity_exhausted`, which names what it lacked. The
`Error` frame carries the prompt length that would fit, and from that the server
answers `context_length_exceeded`. A retry would fail the same way.

## Sliding windows

Some targets (Inkling-2-Mini, Flint, Muse Glimmer) mix layers that attend to the
whole history with layers that read only a window of recent keys. All layers are
paged, but a windowed layer's K/V is needed for the window alone, so a cached
block of 32 tokens has two units:

- Its base unit is one page, with a slot for each layer that no window bounds.
- Its window unit is a few pages of the same size, which hold the windowed
  layers (`Layout::windowUnitPages`; five on Inkling-2-Mini). One page size
  means that a page freed by a window unit can serve as a base unit.

Only the pool and the page tables see pages; the cache and the SSD see blocks
and units. A lane has one page table for its base pages and one for each page of
a window unit (`ModelBatchItem::windowTables`). A layer binds the table of the
page that holds it, so the kernels know nothing of this.

The two units live apart:

- A lane holds the window units of the blocks that its window reads, and lets
  each go as the window passes it. The memory plan prices a request so
  (`kvWindowFloorBlocks`). Admission does too, but only without a writable SSD
  cache: writes in flight can hold units beyond the window.
- A cached state needs the window units of its tail, the last blocks its window
  reads, as a request that resumes there reads them whole. A cached block holds
  its unit only while the tail of a cached state needs it. The state is
  published only if every block of its tail has its unit.
- A unit that nobody holds is free at once.

So a cached block costs its base page alone, 528 KiB on Inkling-2-Mini, and 3.09
MiB inside a tail. Every claim can release states for the units of their tails,
superseded ones first ([the cache's order](#the-caches-order)): a lane's price
counts no tails, so a lane at the limit reaches its planned length only by them.

A block that another command computes again takes that writer's page
(`kv.window.upgrades`), not the reverse, because the writer's next rows read the
page beside its own command's rows, whose last bits can differ.

On the SSD a block's copy has a base part and a window part, each in a file of
its own. A copy holds what its block held, and gains a window part if the block
gains its unit later. A full quota gives up window parts first once no state
needs them. A state can be taken back after a restart only if its whole tail has
window parts of the same copies.

## Disk tier

The [SSD cache](server.md#ssd-cache) holds copies of cached states and KV pages.
RAM and disk copies share one tree of blocks and one order of use. A restored
prefix keeps its copy, so that its next eviction needs no write. KV pages are
written straight from their extents. A state is first copied into one staging
buffer, which frees its memory at once. The memory plan sets this buffer aside,
and it goes back while the tier takes no writes.

The disk plays no part in a dense target's plan, so the tier never changes its
context. A block-sparse target's KV may live there, so its first start counts
the volume's room. Where the plan cannot hold the staging buffer, or no volume
has room, the tier is off, and the start goes on.

### Room and writes

`DiskSpace` measures the volume at each control pass, on the SSD readers'
threads, as a network share can take seconds to answer. Automatic sizing allows
the tier a quarter of what the volume has beyond its floor, its own files
included, up to 32 GiB; a given size is taken as given, while the volume keeps
the floor. KV of running requests may use all of the room above the floor. A
limit that shrinks is met at the next pass by giving copies up. A persistent
tier's limit covers its own cache and those in its directory that no process holds;
the latter go first. When a write finds the volume full although it seems to have
room, for a second time, the tier keeps to what it holds from then on.

`--max-cache-disk-writes` is a budget for each day, a bucket that refills over
time. One gate reads it before the engine starts a write (`DiskBudget::admits`),
so a write that was started is never refused. Once spent, the gate stays closed
until an eighth has refilled, which gives a few useful spells instead of single
writes. Meanwhile the cache behaves as if the disk took no writes, except for
the KV of requests that spill, which their admission paid for.

At most 64 KV writes are in flight, of which copies ahead of need may take a
quarter and spilling requests half, so that a reclaim always gets its own. While
a command waits for SSD reads, writes yield to them for up to 2 ms a MiB.

### Copies ahead of need

A reclaim is quick only if what it takes is already copied. `WriteBehind`
therefore copies restore points of at least 2,048 tokens ahead, one at a time:
the KV of the chain from the root, then the state.

- A temporary tier, which only serves reclaims, copies a point 10 s after it was
  published, and only if within the last minute a claim reached cache that could
  not go without a write. A Mac with enough memory therefore copies nothing ahead.
- A persistent tier must survive a crash, so it copies whenever a conversation
  has grown by 2,048 tokens past its last copied point, and the head of a prompt
  at once. For this it takes room only from what is worth less than what memory
  holds: useless copies, history, and points that no request has used for six
  hours. Otherwise conversations taking turns at a full quota would rewrite each
  other's chains without end.

Both wait while the tier serves a restore, a reclaim or a spilling request. A
clean stop gives the points that wait up to 6 s.

### What a full quota gives up

A full quota ranks each copy by what losing it costs (`Cache::freeDiskSpace`),
and within a rank gives up the oldest first:

1. Nothing: KV that no state restores through, and window parts no state needs.
2. A write, or a long way back: history, and copies of what memory still holds.
3. A hit: the only copy of a restore point.
4. A request: the only copy of a state in use.

A write takes room only from what is worth less than itself, or it is refused
and its item leaves without a copy. What a queued or running request will
restore is never given up for a copy. A restore marks the whole chain as used,
not only its tip. Without that, the roots of all conversations were the oldest
copies, and one demotion broke one conversation after another.

### Files and slots

There is one file for KV pages, one for states and, with sliding windows, one
for window parts, all under one quota. A slot is its payload in host pages at
its index times that size. A freed slot returns its quota at once, and its
blocks to the volume as a hole as soon as the file's worker gets to it. APFS
fills small gaps before a write past the end of a file, and allocates up to a
write into a hole at the end. `SlotFile` therefore punches the gap again, and
cuts the file off after its last live slot. The blocks of the files then match
the live slots to within what APFS allocates ahead.

Without `--persistent-cache` the files are temporary and unlinked as they are
created, so nothing remains after a crash. With it they stay in the cache's
directory, each beside a file of records, for one engine at a time.

Every slot and record is enciphered with AES-256 in counter mode under a random
nonce of its own: a temporary file under a key that lives in its memory, a
persistent one under a key derived from the server's `thinking.key`. File sizes,
times, the model's namespace and the length of each stored reply stay visible.

All transfers bypass the page cache. States move on their file's worker, which
reads and enciphers them in parts on several cores. KV pages are read by the
engine's SSD readers, several at once. A transfer runs beside commands: no
command writes a cached page or uses a page before its read has landed. A failed
KV write leaves the page in memory. A failed read drops the copy, and the request
resumes from what is left. A write that fails for another reason than a full
volume ends all writes to that file.

A persistent copy carries a CRC-32C inside its enciphered record, checked at its
first reads after a restart. In a file whose pages are read by blocks, each block
has its own. A copy that fails is a miss, or, where a running request reads the
block, `kv_unreadable` for that request.

## Native protocol

The server and the engine exchange binary frames over the engine's stdin and
stdout. `runtime/engine/Protocol.hpp` gives every layout, `server/protocol.py`
mirrors it, and `protocol_golden.txt` pins both, so the two must be of one
version. Undefined flag bits are refused.

### From start to stop

The engine opens its transport before it reads its command line, so that every
failure can be reported. It sends `Warming` after each step of the warm-up
([warmup and pipelines](#warmup-and-pipelines)), then `Ready` with what it
serves: lanes, context, images, the vocabulary and stop tokens, against which
the server checks its tokenizer. A start that fails sends `StartFailed` instead,
with a class of failure by which the server decides whether to start again and
the app chooses its words. An engine that ends without either ends the start
with how it exited.

`Stop` ends a request whose text met a stop condition as completed; `Cancel`
ends it as cancelled. An engine whose input closes stops as on a stop signal.

`runtime/Supervision.hpp` holds every time limit that one process holds another
to, with its reason. The server derives its own from these
(`server/supervision.py`), and the app mirrors one. Change them there alone.

### Thinking budgets

A request may carry a thinking budget: the number of tokens, the tokens that end
thinking, and, for models that open their thinking themselves, the tokens that
open it. The engine counts as it selects tokens. Where the budget runs out, it
sets the selection of that depth and of all deeper rows to the end tokens,
unless the row's path has already ended thinking, so acceptance cuts the draft
there. The rest of the end becomes the lane's next proposals. A lane with no
budget left cannot open thinking again, as the opening token's logit becomes
-inf. For a constrained request the end waits until the grammar admits it.
Requests without a budget cost nothing.

### Scores

A score request names 2 to 255 tokens and gets their fp32 logits after the
prompt, with no sampling, draft or output. It may fill the whole context.

## Failures and crash traces

A result that is not finite fails one request, not the engine. The last row of
each lane's final hidden is checked in every prefill chunk, and every selection
finds a row without a selectable token. The request ends with
`model_result_invalid` before anything of the failing step reaches the cache or
the client; the rest of the batch goes on. If it had restored a cached state,
that state is dropped, so the next request computes it again. The memory of such
a request is cleared where a later holder could read it: attention weighs rows
past a request's end by zero, and zero times NaN is NaN. GPU faults and broken
invariants of the engine stay fatal, and the server starts a new engine.

Request logs leave out bodies. Crash traces need `SPLASH_CRASH_TRACE=1`, since
they can hold private conversations in plain text. An engine that fails after
Ready then leaves its last frames in `~/Library/Logs/Splash/crash/`, at most 512
frames and 16 MiB, and the newest four traces are kept.
`python -m server.crash_trace TRACE`, run from the root of the checkout, replays
one. A frame over 16 MiB, such as a large image, is kept only as a digest, and
its trace cannot be replayed.
