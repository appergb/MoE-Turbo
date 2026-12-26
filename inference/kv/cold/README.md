# MFlashKV-style cold-tier KV file (`inference/kv/cold`)

Small, dependency-free C++17 storage slice for the NVMe/cold tier: one file per
segment, 4 KiB aligned header + payload, bounded asynchronous I/O, cancellation
and reclamation, short-read failure detection, and version/generation checks.
Payload bytes are opaque and are never transformed or quantized.

## Files

| File | Responsibility |
| --- | --- |
| `page_layout.hpp` | 4 KiB geometry, packed-block lookup (`locate_packed_blocks`), `cover_pages`, `coalesce_pages`. Pure metadata, owns no data. |
| `crc32c.hpp` | CRC32C (Castagnoli) used by the header check; reusable for manifests. |
| `aligned_buffer.hpp/.cpp` | Move-only 4 KiB aligned buffer (`VirtualAlloc` on Windows, `posix_memalign` elsewhere). |
| `cold_file.hpp/.cpp` | `ColdFile`: header validation, 4 KiB aligned async read/write, bounded concurrency, cancel/reclaim, close/drain. Windows IOCP + OVERLAPPED; POSIX worker-pool fallback for local tests. |

## File format (`kColdFormatVersion = 1`)

The first 4 KiB page is a little-endian header; payload offsets passed to
`ColdFile` are relative to the start of the payload (payload byte 0 is file
offset 4096). Every I/O offset, length and buffer address is a multiple of
4096, satisfying 512-byte and 4096-byte logical sectors for Windows
`FILE_FLAG_NO_BUFFERING`.

| Header offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Magic `MFLKCOLD` |
| 8 | 4 | Format version (`1`) |
| 12 | 4 | Header bytes (`4096`) |
| 16 | 4 | Page bytes (`4096`) |
| 20 | 4 | Flags (`0`) |
| 24 | 8 | Payload capacity in bytes (nonzero multiple of 4096) |
| 32 | 8 | Generation (caller-assigned) |
| 40 | 4 | CRC32C of the 4096-byte header with bytes 40..43 zeroed |
| 44 | 4052 | Reserved, zero |

`create` pre-sizes the file to `4096 + capacity_bytes` and flushes the header.
`open` rejects (`ColdFileError`): bad magic/geometry (`bad_header`), format
version or expected generation mismatch (`version_mismatch`), CRC mismatch
(`checksum_mismatch`), or a file size different from header capacity
(`size_mismatch`). The header page is never addressable as payload.

Logical blocks are packed without padding; bytes are stored in order. The
canvas layout helper maps block indices to covering page ranges. A 4-cell Q8_0
QSA block is `4 * 1088 = 4352` bytes:

```cpp
auto loc = moe_turbo::kv::locate_packed_blocks(block_index, 1, 4352);
// loc.byte_offset, loc.byte_len = 4352
// Covering pages: loc.page_offset .. loc.page_offset + loc.page_bytes (usually 2 pages)
// Payload bytes inside the read buffer start at loc.byte_offset - loc.page_offset.
```

`locate_packed_blocks(0, 16, 4352)` returns exactly 17 pages (16 blocks fill
69,632 bytes), matching the contiguous 16-blocks-in-17-pages layout discussed in
`docs/architecture/INFERENCE.md`. Writes must cover whole pages (batch the
covering page range of a run of blocks); reads may fetch the covering range and
copy out the exact `byte_len` payload bytes. Any padding outside payload bytes
is never returned as KV data.

## Async contract

- `try_read(offset, buffer)` / `try_write(offset, buffer)` transfer buffer
  ownership on acceptance (`id != 0`, returned buffer is empty). Exactly one
  terminal `ColdCompletion` is delivered per accepted request, and it always
  returns the buffer. A `busy` or `closed` rejection returns `id == 0` with the
  buffer intact.
- `max_inflight` bounds accepted-and-unreaped requests (`in_flight + completed
  but unreaped`). Reaping a completion (`poll`/`wait`) frees the slot.
- `cancel(id)` / `cancel_all()` record cancellation intent only. A buffer never
  returns before its terminal completion is observed. The terminal status is
  `ok` if the OS completed the transfer first, else `cancelled`.
- Terminal statuses: `ok`, `cancelled`, `short_read`, `short_write`, `io_error`
  (with `os_error`). A read that produces fewer bytes than requested (including
  EOF) is `short_read`; data in a non-`ok` buffer must not be used.
- `close()` stops submissions, cancels in-flight requests, waits for every
  completion (releasing buffers), then stops the worker and closes handles. The
  destructor performs the same drain. Do not call `close()` concurrently with
  other member calls; all other public methods are thread-safe.
- `flush()` blocks until previously completed writes are durable
  (`FlushFileBuffers` on Windows, `fsync` on POSIX).
- Buffer lifetime: `AlignedBuffer` owner -> `try_*` -> request -> terminal
  `ColdCompletion::buffer` -> caller reuse/destroy. A completion also carries
  `generation`; compare it before using a late result after reload/open.

## Windows engine notes

- `ColdFile` opens with `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` and
  `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`. If CreateFile
  rejects unbuffered mode (`ERROR_INVALID_PARAMETER`, `ERROR_NOT_SUPPORTED`,
  `ERROR_INVALID_FUNCTION`), it retries with `FILE_FLAG_OVERLAPPED` only and
  reports `backend == "win-iocp-buffered"`, `unbuffered() == false`. Alignment
  rules stay enforced.
- Requests are posted with `ReadFile`/`WriteFile` and an `OVERLAPPED` embedded in
  the request (stable heap address until the completion packet is consumed).
  A dedicated worker thread owns the IOCP (`CreateIoCompletionPort` +
  `GetQueuedCompletionStatus`) and publishes completions.
- `CancelIoEx(handle, &overlapped)` is called for cancel/close; the completion
  packet is still awaited. A short/EOF read or write (bytes != requested, or
  `ERROR_HANDLE_EOF`) maps to `short_read`/`short_write`.
- Requires Windows 10/11 x64 (`_WIN32_WINNT 0xA00`); logical sector size must be
  <= 4096 bytes (standard 512e / 4Kn NVMe volumes).

## Upstream integration (Qwen4 QSA / `HkChunkedMirror`)

Keep lookup metadata separate from data residency:

```cpp
// Lookup: identity -> plain location, no buffer ownership.
struct BlockKey { uint32_t layer, block, plane; uint32_t seq_epoch; /* model/precision ids */ };
struct Entry { uint64_t generation; uint64_t byte_offset; uint64_t byte_len; };
// index: BlockKey -> Entry (owned by the engine/repository; validate identity on hit)

// Residency: ColdFile + AlignedBuffer owned by the I/O request.
moe_turbo::kv::ColdFile cold = moe_turbo::kv::ColdFile::open(segment_path, open_opts);

// Prefetch during the 3 GDN/MoE layers before the next QSA layer:
const auto loc = moe_turbo::kv::locate_packed_blocks(block, 1, block_bytes); // or stored Entry offsets
auto sub = cold.try_read(loc.page_offset, moe_turbo::kv::AlignedBuffer(loc.page_bytes));
// On submission, verify identity/version; on completion:
moe_turbo::kv::ColdCompletion c;
if (cold.wait(c) && c.id == sub.id && c.status.ok() && c.generation == entry.generation &&
    c.offset == loc.page_offset) {
    const uint8_t* raw = c.buffer.data() + (loc.byte_offset - c.offset); // exact block bytes
    std::memcpy(pinned_chunk_row_target, raw, loc.byte_len);             // or cudaMemcpyAsync from raw
}
// For H2D from c.buffer: keep `c` (owner of the aligned buffer) alive until the
// CUDA stream/event fence confirms the copy finished, then let it release.
```

- **Eviction / put**: copy dirty block bytes unmodified into an `AlignedBuffer`,
  submit `try_write(page_offset, ...)`, wait for `ok`, call `flush()` when the
  manifest/checkpoint requires durability, and only then publish the new
  `Entry`/manifest. On any failure do not publish; keep the last valid manifest.
  Never submit overlapping ranges concurrently; wait for a write's `ok`
  completion before reading or publishing that range.
- **Demand miss**: use `try_read` directly (never dropped by prediction budgets);
  on `short_read`/`io_error`/generation mismatch, discard the buffer and follow
  the engine's recovery path (recompute or another replica).
- **Cancellation**: when a prediction turns out wrong, call `cancel(id)` and keep
  the buffer reserved until `wait()` delivers the terminal completion.
- **No precision change**: the cold tier only copies bytes; `block_bytes` may be
  any positive size (e.g. 4352 for 4-cell Q8_0, 4096+256 for split layouts).
  Quantization/dequantization belongs entirely to upstream kernels.
- Upstream owns per-block identity/checksum in its manifest (`crc32c` is
  available in this folder); this slice validates the file header version/CRC
  and generation. `create` truncates an existing path, so write new generations
  to a fresh path and swap manifests atomically.
- Each `ColdFile` owns one completion worker thread on Windows (a worker pool
  on the POSIX fallback). Open one `ColdFile` per segment or layer file, not
  per block, and share it across prefetch/demand callers.

## Build and local checks (root CMake is managed by the main process)

Windows (MSVC) command line used by the main process for a standalone check:

```bat
cl /nologo /std:c++17 /EHsc /W4 /WX /permissive- /I. ^
   inference\kv\cold\aligned_buffer.cpp inference\kv\cold\cold_file.cpp ^
   verification\kv\cold\contract.cpp /Fe:.work\kv-cold\contract.exe
cl /nologo /std:c++17 /EHsc /W4 /WX /permissive- /I. ^
   inference\kv\cold\aligned_buffer.cpp inference\kv\cold\cold_file.cpp ^
   verification\kv\cold\bench_roundtrip.cpp /Fe:.work\kv-cold\bench_roundtrip.exe
```

`contract.exe` and `bench_roundtrip.exe` create their temp files under
`.work/kv-cold` relative to the current directory (pass a work dir to
`contract.exe` if run from another directory).

POSIX/macOS local verification:

```sh
clang++ -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -Werror -pthread -I. \
  inference/kv/cold/aligned_buffer.cpp inference/kv/cold/cold_file.cpp \
  verification/kv/cold/contract.cpp -o .work/kv-cold/contract
.work/kv-cold/contract .work/kv-cold

clang++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -pthread -I. \
  inference/kv/cold/aligned_buffer.cpp inference/kv/cold/cold_file.cpp \
  verification/kv/cold/bench_roundtrip.cpp -o .work/kv-cold/bench_roundtrip
.work/kv-cold/bench_roundtrip --bytes 33554432 --ops 2048 --inflight 8
```

The POSIX backend is a `pread`/`pwrite` worker pool (with `F_NOCACHE` on macOS)
so the same tests and measurements run locally. It is not the Windows IOCP
path: Windows compilation and measurement must be run by the main process.
