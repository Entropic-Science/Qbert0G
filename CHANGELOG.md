# Changelog

## Unreleased

### Added

- **Offline fleet structure audit** — `scripts/fleet_audit.py` consumes
  `record_dump.py` manifests (re-verifying every segment SHA) and runs three
  lanes the live instrument has no equivalent for: an autocorrelation z
  battery over ALL lags to `--max-lag` with a Bonferroni threshold over the
  run, per-segment spectral flatness against the white-theory constant
  exp(-gamma), and an all-pairs Gram cross-correlation of bit blocks pooled
  across every dump on the command line. Motivation: a CipherStone
  QBERT-family source in an external archive was caught dead only by
  cross-stream Gram correlation (z = 15.4) and within-stream serial
  structure (lag-1 z = 6.9) — byte-mean statistics served it happily. Exit
  code 1 on any flag so it can gate a study or CI run. Offline analysis of
  recorded dumps; does not touch the live path.

- **Every answer names the server's version.** `EntropyResponse` has a new
  field 18, `server_version`, set to this package's version on every answer of
  `GetEntropy` and `StreamEntropy`, the empty answer to `end_of_reply`
  included. `api_level` says what the server understands; the version says
  which release served the bytes. qr-sampler keeps it and its health route
  reports it, so the evals harness can store, with a run, which entropy server
  the run drew from. An older client ignores the field. The package version is
  now 1.1.0 so that this release can be told from the one before it.

### Changed

- **A test no longer times a control against a card.**
  `test_a_control_does_not_queue_behind_a_card` dropped its 0.2 s bound, which
  a loaded machine broke; it still requires the control's answer to arrive
  while the card is reading.
- **The throughput check measures mixes of card and control replies.**
  `scripts/throughput_check.py` compared the cards with the control at the
  same concurrency, one after the other, at 80 bits discarded. A study keeps
  at most as many card replies in flight as there are cards, beside any number
  of control replies, so the tool now has two commands. `reads` gives the
  latency of one draw by draw size (each card alone, all cards at once, the
  control; with `--readers-per-card` several readers on every card; paced or as
  fast as answered). `streams` runs mixes written `q+c`
  (`2+3`: two card replies beside three on the control; `0+4`: the control
  alone) through the engine with the request a study sends, and reads the
  engine's token logs: a cell passes when no token fell back, every card reply
  stayed on one card, no card held more than its even share of the card
  replies at once (so several replies may share a card: `4+4` on two cards), the card
  streams kept the control streams' tokens per second within the margin, and
  all streams kept those of the same mix at the smallest draw size. Only the
  last comparison finds a draw that is too large: the engine waits for the
  slowest draw of a batch, so a card draw slows the control replies beside it
  as much as its own. The discard is an argument (`--discard-bits`). The record
  `throughput_<UTC>.json` is replaced by `throughput_reads_<UTC>.json` and
  `throughput_streams_<UTC>.json`; `compare_concurrency`,
  `largest_passing_draw` and `draw_size_grid` are gone.

- **The ideal byte in `scripts/characterise.py` is one uniform byte.** `u`
  under AES in a characterisation report is computed with the constants the
  engine samples with. qr-sampler corrected its standard deviation from
  `255/sqrt(12)` = 73.612 to `sqrt((256^2 - 1)/12)` = 73.900, and the script
  follows (`IDEAL_STD`). A report made before this has a `u` under AES whose
  `z` is 0.39% too wide. `tests/test_qr_sampler_seam.py` now compares the two
  constants.

- **A request no longer waits for the database.** Every request used to pay
  two synchronous SQLite commits on the daemon's one connection (the time the
  key was last used, and its usage count): 5 ms of a 6 ms draw on the
  deployment box, for a card and for a PRNG control alike, with all keys and
  sources queued behind the same disk. At 160 draws per second the median
  draw took 13 to 14 ms and the slowest percent 65 ms and more. Keys and
  today's usage are now held in memory (`accounting.py`) and the database is
  written behind the requests: one transaction every `database.sync_interval`
  seconds (new key, default 2, at most 60) and one more when the daemon
  stops. What this changes for an operator:
  - The daily byte limit is checked against the count in memory, so it is as
    exact as before. `qbert0g keys usage` reads the database and can be
    behind by one interval while the daemon runs.
  - A change made with `qbert0g keys` (a limit, `disable`, `delete`) reaches
    a running daemon with its next sync, within one interval, and no longer
    with the next request. A new key works at once.
  - A daemon that is killed loses the usage counts of at most one interval.
    A clean stop (SIGTERM, SIGINT) loses nothing. A failed write is logged
    and its counts go out with the next sync.
  - The provenance log is unchanged: one record per served request, written
    before the bytes leave (an append of about 10 microseconds).
  - One daemon per database file.
- **The rate limiter's cost no longer grows with the rate.** A key's window
  is a queue of request times: a request drops the expired ones from the
  front and adds its own. It used to rebuild the whole window on every
  request (0.17 ms per request at 160 requests per second).
- **`qbert0g sources list` opens no device.** It lists what the config names
  (availability `configured (not probed)`). Beside a running daemon the old
  behaviour failed with "Device or resource busy" on every card and showed
  them as `error`. `--probe` opens the devices as before and reports their
  availability: only while no daemon runs, because a card allows one reader
  and its error bits clear when read.
- `Database.validate_api_key` only reads; `Database.record_usage` is replaced
  by `Database.write_usage` (many keys and days, one transaction, rolled back
  as a whole on failure). `RequestGate` takes the `Accounting`, not the
  `Database`.

### Added

- **`scripts/draw_latency.py`: does the latency of a draw stay flat under
  load?** Sends standard AES-conditioned draws at a fixed total rate from one
  process per client (one per card, pinned, and any number on a control) for
  a fixed time, on a clock, so a slow server shows as latency. Writes
  `draw_latency_<UTC>.json` with median, 95th and 99th percentile per minute
  and for the whole run, and a verdict: flat when the 95th percentile of every
  later minute stays within 1.5 times that of the first five (or within one
  millisecond) and no draw failed. Keys come from the environment.
- **Characterisation, the instrument check and the throughput check**
  (spec 5.7 and 11). `scripts/record_dump.py` takes raw dumps of one card
  through the running daemon with a JSONL manifest (UTC time, offset, length,
  SHA-256 per segment). `scripts/characterise.py` turns a manifest into the
  version 2 fingerprint and a dated, versioned report: byte histogram, share
  of ones, byte mean and spread, bit and byte correlations, two min-entropy
  estimates of a 16-byte block, the draw statistic at 4,800 and 12,800 bytes,
  the uniformity of `u` under AES, raw frozen and raw sliding, the Allan
  deviation of the draw mean, the recommended window `W` and age bound, when a
  frozen baseline is stale, and the identity of the run. Its reference
  arithmetic is `qbert0g.baseline`'s. `scripts/fit_fingerprint.py` stays as a
  thin entry point (`--manifest` runs the characterisation; plain dumps still
  give a version 1 file). `scripts/instrument_check.py` bends a recorded or
  synthetic stream by a known amount and fails when the shift under frozen or
  sliding is outside its tolerance. `scripts/throughput_check.py` compares
  the engine's tokens per second with entropy from the cards and from the
  uniform PRNG control at rising concurrency, names the highest concurrency
  and the largest draw size that pass, and writes `throughput_<UTC>.json`
  (standard library HTTP only).
- **`docs/INSTRUMENT.md`**: the one description of the raw instrument.

### Changed

- **Two cards, one card per reply.** New `pools:` section; a pool id joins
  the one namespace of devices, controls and profiles, and API keys bind to
  it (`qbert0g keys update --device dragonfly`). A reply (`reply_id`) is
  served by one card of the pool from its first draw to its last; a new
  reply gets the online card with the fewest active replies (drew within
  `active_window_s`), a tie going to the earlier card, so one reply at a
  time always gets the first card. `device` pins a card of the key's pool
  (any other pin is `INVALID_ARGUMENT`); a request without a reply id gets
  the first card; `end_of_reply` and `affinity_ttl_s` end a binding. A pool
  never fails over: a card that fails mid-reply is `UNAVAILABLE` for that
  reply, and new replies are not given a card in `ERROR`. Provenance of a
  pooled read gains `pool` and `affinity` (`new` / `bound` / `pinned`). A key
  bound to a single device behaves as before.
- **The device lock is a two-rank first-come queue.** Interactive draws and
  the coherence monitor queue in rank 0, research draws (`request_class:
  research`) in rank 1. A pooled read and a profile input wait on the lock in
  their rank; the 10 ms polling path stays for keys bound to one device.
- The shared deployment config pools both cards (`dragonfly`) and lists both
  in `integration.sources`.

- **Conditioning is AES-128, as in the ANU QRNG; the hashes are retired.**
  Mode `aes128` encrypts every 16-byte raw block on its own with AES-128
  under one public key and serves the first `(128 - discard_bits) / 8` bytes
  of each result. Defaults: key `00000000000000000000000000000000`, 80 bits
  discarded (48 served). No chaining, no counter, no key renewal, no secret;
  the discard is whole bytes between 64 and 120 (the half rule, fixed in
  code). Request metadata: `qr-conditioning: aes128`, optional
  `qr-conditioning-key` and `qr-conditioning-discard-bits`; the echo is
  `aes128;<key>;<bits>`. New `conditioning:` keys `modes`, `default_key`,
  `default_discard_bits`, `discard_bits`, `keys`; `allow_request` now
  defaults to `true`. The provenance fact adds `key`, `discard_bits` and
  `served_sha256`. New dependency: `cryptography>=42`.
- **Retired and refused:** `hash_truncate` with SHA-256, SHA-512, SHA3-256
  and BLAKE2b; the headers `qr-conditioning-hash`, `qr-conditioning-in-bytes`
  and `qr-conditioning-keep-bytes` (refused with `INVALID_ARGUMENT` and the
  retirement message, never served raw in their place); the config keys
  `hashes`, `default_hash`, `default_in_bytes`, `default_keep_bytes` and
  `max_in_bytes` (the server does not start); and the device mode
  `post_processing: sha256`, globally or on a device (the server does not
  start). The purity label loses its branch for that device mode.
- **`entropy_service.proto` gains the draw context** (request fields 3-10,
  response fields 5-17: reply id, token index, control seed, request class,
  raw reference, card pin, end of reply; api level, keying, reference
  statistics). proto3 additions. Every `EntropyResponse` reports
  `api_level = 2`; the gate reads the reply id, token index, seed, request
  class, reference and card pin and passes them to the source router. A
  request with `end_of_reply` is answered without a read, a record or an
  error. An unknown `request_class` is refused with `INVALID_ARGUMENT`.
- **PRNG controls are keyed and hold no state between draws.** A draw is
  `Philox(key=key, counter=[0, 0, 0, position])` (the generator of
  qr-sampler's `entropy/seeded.py`): `prng_uniform` serves its bytes,
  `prng_resample` the pool window at an offset drawn from it, `prng_markov`
  a chain started afresh on every draw. The key is the request's seed
  (`keying: seed`, position = token index), or
  `sha256(control_seed ‖ 0x00 ‖ reply_id)[:16]` (`reply`), or the same with
  a per-request 128-bit nonce at position 0 (`nonce`, for callers that send
  no context). A seed sent to a card or a profile is ignored and no
  `keying` is returned. Bytes no longer depend on concurrency, arrival order
  or a restart; the per-control locks are gone. Provenance: control facts
  carry `keying`, `seed` or `control_seed`, `nonce`, `reply_id`,
  `token_index`, `position`, `generator` (and `window_offset` /
  `model_sha256`); every record carries `reply_id`, `token_index` and
  `request_class`. `stream_offset_bytes` and `draw_index` are gone, and
  `conditioning_check.py replay` refuses a record from before this change.
  `coherence null` keys each side by its control seed at position
  `evaluation`.
- **`scripts/conditioning_check.py`** has two commands: `replay` replays a
  conditioned read from its provenance record (a control from the record, a
  card from a dump) and compares with `served_sha256`; `stats` is the former
  dump diagnostic, now raw against AES.

- **The provenance log is bounded.** New `provenance.max_bytes` (default
  256 MiB) and `provenance.keep_files` (default 3): when the next record
  would take the file past `max_bytes` it is rotated to `<path>.1` and the
  archive beyond `keep_files` is dropped. The log used to grow without limit
  (21 GB in five months on the shared box). `max_bytes: 0` restores the old
  behaviour for study runs that must keep every record. A rotation failure is
  a write failure, so `strict` covers it.

### Added

- **Raw references: frozen and sliding** (`baseline.py`). A raw
  `EntropyRequest` may set `reference` to `frozen` (the serving source's
  version 2 fingerprint) or `sliding` (the last `W` reads of that source,
  none older than `window_max_age_s`, before this one). The response
  carries `ref_applied`, `ref_mean`, `ref_se`, the draw's byte mean
  `ref_stat`, both `z_frozen` and `z_sliding`, the fingerprint hash and the
  window's size, fill and bytes; the statistic and both `z` travel on every
  raw read of a tracked source, whatever was asked. Until the window holds
  `W` reads, `sliding` is served as `frozen` (cold start). A reference on a
  conditioned request is refused with `INVALID_ARGUMENT`; on a source
  without a window with `FAILED_PRECONDITION`. `ideal` does nothing on the
  server. Every raw read of a tracked source is observed right after the
  read, under the device lock: byte-path draws of any mode (a conditioned
  draw on its raw bytes), PurityService draws, profile inputs and the
  coherence monitor's reads; nothing is read for the window. Provenance
  gains `baseline` on every tracked read and `reference` when one was
  asked. New config section `reference:` (`window_draws`,
  `window_max_age_s`, `sources`); every id in `sources` needs a version 2
  fingerprint or the server does not start.
- **Fingerprint schema 2:** `byte_acf` (lags 1-16), `byte_neff_factor`
  (cross-checked on load), `draw_sd` (measured scale of the draw mean per
  size, with its block count), `block_min_entropy_bits`, `device_mode`. A
  file without `schema` is version 1, loads as before and serves
  PurityService draws only.

- **Per-request conditioning: `hash_truncate`** — new `conditioning:` config
  section (`allow_request`, `hashes`, `default_hash`, `default_in_bytes`,
  `default_keep_bytes`, `max_in_bytes`; off by default). A byte-path request
  selects it in gRPC metadata (`qr-conditioning: hash_truncate` plus optional
  `qr-conditioning-hash` / `-in-bytes` / `-keep-bytes`); the gate reads the
  raw bytes the transform needs, hashes each `in_bytes` block on its own and
  serves the first `keep_bytes` of each digest. `keep_bytes <= digest // 2`
  and `in_bytes >= 2 * keep_bytes` are fixed in code. The applied conditioning
  is echoed in initial metadata (`qr-conditioning-applied`) and recorded, with
  the raw block's sha256, under `conditioning` in the provenance record. The
  per-request byte cap is checked against the raw bytes read. Requests with no
  header are served raw exactly as before; PurityService draws refuse
  conditioning. No proto change.
- **`prng_resample` control** — seeded PCG64 picks one contiguous window per
  request from a frozen recorded device pool (`pool:` path; sha256 and size
  checked at startup, minimum 1 MiB). The matched control for a non-uniform
  raw stream. Provenance facts add `pool_sha256`, `pool_bytes`, `draw_index`,
  `window_offset`; `controls.resample_window_bytes` regenerates a served block
  offline.
- **Scripts** — `scripts/record_pool.py` records a pool through the running
  daemon; `scripts/conditioning_check.py` reports the block-draw statistics of
  a raw dump under raw, hash_truncate and resample.

- **SourceRouter: profiles and controls are servable sources** — devices,
  PRNG controls and profiles form ONE id namespace; API keys bind to any of
  them (`qbert0g keys create --device qq-match`) and `device_id` in both
  protocols carries the serving source id (the profile id for profiles).
  Plain device ids behave exactly as before, failover included. **Profiles
  never fail over**: an unavailable input fails the request `UNAVAILABLE`
  (an experiment arm must never silently change composition). Paired
  quantum-quantum xnor reads take the two device locks in lexicographic id
  order, flush each device ONCE at request start (new
  `DeviceManager.acquire_for_profile` / `read_chunk_locked` seam), read
  alternating `profiles_defaults.chunk_bytes` chunks with per-chunk
  monotonic-ns timestamps, and compute `max_pair_skew_ns` (WARNING above
  `profiles_defaults.max_skew_ns`, served anyway). Mixed quantum/PRNG
  profiles read the quantum input first. Byte caps / rate limits / usage
  account SERVED bytes only; raw consumption is a provenance fact.
- **Provenance log** — `provenance:` config section (`path`, `strict`);
  append-only JSONL with one record per served request (both protocols AND
  the CLI): source id, protocol, `sequence_id`, served bytes, transform,
  per-input facts — `kind` (`"quantum"` / `"prng"` / `"mock"`), hardware
  chunk timestamps + `flushed_bytes` + `error_present`/`error_bits` (chardev
  health snapshot), PRNG `seed` + `stream_offset_bytes` + `model_sha256`.
  Write failure logs ERROR and serves the request; `strict: true` inverts
  (request fails `INTERNAL`) for study runs.
- **CLI: `qbert0g sources watch --ids A[,B]`** — bitstream sync viewer
  (spec §14 addendum): one small paired read per row through the exact
  SourceRouter serving choreography (lexicographic lock order,
  request-start flush, per-chunk monotonic-ns timestamps); prints the raw
  streams side by side (MSB-first, the normative profile bit order) with
  per-source capture timestamps, capture→print latency, an agreement line
  (`|` agree = the XNOR output, `.` differ) with running agreement %, and
  the pair skew `dt` in µs (ASCII-only output — survives cp1252 pipes).
  Single-id mode drops the agreement line.
  Devices only; no provenance — an operator eyeball tool, not a serving
  endpoint.
- **CLI: `qbert0g sources list`** (devices/controls/profiles with kind,
  transform, inputs, availability) and **`qbert0g profiles pull --id X
  --bytes N --out F`** — offline generation through the EXACT SourceRouter
  serving path (no gRPC, no gate), writing a `protocol: "cli"` provenance
  record. The acceptance proof is distribution-agnostic: a pulled pp-match
  block is regenerated byte-for-byte offline from its provenance record
  alone (no entropy threshold anywhere, per the binding amendment).
- **PRNG control sources and profile transforms (config + pure layer)** —
  groundwork for serving experiment arms (QQ / QP / PP match streams,
  parity extraction) as first-class source ids:
  - `controls:` config section + `controls.py`: seeded PRNG sources,
    loudly NOT quantum — `prng_uniform` (canonical stream = little-endian
    bytes of successive PCG64 64-bit raw outputs; NOT `Generator.bytes()`,
    whose per-call word truncation would make the stream depend on request
    chunking) and `prng_markov` (order-1 byte Markov chain from an npz
    model, one 64-bit draw per byte, `prev_byte` persistent across
    requests within a server session). 128-bit hex seeds are REQUIRED (no
    silent time-seeding); every control tracks `stream_offset_bytes` so
    any served block is regenerable offline from
    `(source_id, seed, stream_offset_bytes)`.
  - `profiles:` config section + `profiles.py`: pure transform library —
    `identity`, `xnor` (agreement: output bit = 1 where inputs agree) and
    `parity` (tapped XOR decimation; consumption
    `stride*(m-1) + max(taps) + 1` bits). Bit order is numpy
    `unpackbits`/`packbits`, MSB first within each byte (pinned in tests).
    Validation: one id namespace across devices + controls + profiles, no
    profile nesting, per-transform arity, and a **period-4 guard**
    (pairwise tap distances / strides that are multiples of 4 are
    rejected unless `params.allow_period4: true` — known hardware
    periodicity).
  - `profiles_defaults:` config section (`chunk_bytes`, `max_skew_ns`)
    for the paired-read serving path (SourceRouter, upcoming).
  - `scripts/fit_markov.py`: fits the `prng_markov` npz model from raw
    device dumps (Laplace +1 smoothing) and prints a model-vs-dump
    statistical fingerprint (byte mean, per-bit P(1), lag-1 correlation).
  - New runtime dependency: **numpy** (controls + parity transform).

- **`chardev` device type** — PCIe Dragonfly cards exposed as plain
  character devices (`/dev/qrngDF*`). No pyqcc, no qcc-cli `-P` chain:
  the server serves whatever the driver DMA delivers (`post_processing`
  is rejected on this type), with no one-shot size limit. Optional
  `pci_address` on the device entry enables, via sysfs:
  - **freshness translation** of the serial flush contract: before every
    measurement, `ready_count` (32-bit words) is read and
    `ready_count * 4` buffered bytes are drained (tracked per measurement
    as `last_flushed_bytes` for provenance); without `pci_address` a
    one-time warning marks the device as flush-unavailable;
  - **health snapshot** per measurement: `error_present` / `error_bits`
    (clear-on-read — Qbert0G must be the only reader on the box), exposed
    through `get_device_status`.

## 1.0.0 — 2026-07-03

Breaking upgrade: Qbert0G becomes an installable package that natively serves
qr-sampler's wire protocol alongside its public one, and its configuration is
aligned with the qthought deployment contract. **No backward compatibility is
kept** with the pre-1.0 layout or config schema.

### Added

- **`qr_entropy.EntropyService`** registered on the same server as
  `qrng.QuantumRNG`: `GetEntropy` (unary) and `StreamEntropy` (bidi), with
  verbatim `sequence_id` echo (enables qr-sampler `echo_verified`),
  `generation_timestamp_ns`, and `device_id`. qr-sampler clients now work with
  their **default method paths** and can use `bidi_streaming`.
- **Installable package + CLI**: `pip install .` provides `qbert0g` with
  `serve`, `keys` (absorbs `manage_keys.py`), and `check-config` subcommands.
- **UNIX-domain-socket binding** (`server.unix_socket`) alongside TCP.
- **`dragonfly` device type** (qcc serial protocol, high-rate, streaming-mode
  friendly) and **`mock` device type** (os.urandom, loudly labelled NOT
  quantum) for hardware-free development and CI.
- **Freshness contract in config**: `freshness.flush_device_buffer` now
  flushes the serial RX buffer before **every** read (one-shot included, not
  just streaming); `emit_generation_timestamp`; `allow_pooling` /
  `allow_pregeneration` as refuse-if-true declarative guards.
- **Test suite** (46 tests): config, database, devices, both gRPC services
  end-to-end, and a live cross-repo seam test against qr-sampler's
  `QuantumGrpcSource` (unary, bidi, echo-verified prefetch, legacy path).

### Changed

- **Config schema replaced** (strict validation; unknown keys rejected):
  `service:` → `server:` (+ `unix_socket`), `admin_api_key` → `auth.api_key`
  (+ configurable `auth.header`), `database_path` → `database.path`, limit
  defaults → `limits:` (`max_bytes_per_request`, `max_bytes_per_day`,
  `rate_limit_per_minute`), integer `post_processing_mode` → named
  `post_processing.mode: raw|sha256|raw_samples` (global, per-device
  override). Default TCP bind is now `127.0.0.1` (binding `0.0.0.0` warns).
- **Layout**: `app/` + root `proto/` → `src/qbert0g/` (`config`, `database`,
  `devices`, `gate`, `server`, `cli`, `proto/`). Global singletons
  (`get_config`, `get_database`, `get_device_manager`) removed — everything
  is constructed explicitly and injected.
- Both services share one request pipeline (`gate.RequestGate`): auth, rate
  limit, byte caps, failover and usage accounting are protocol-independent.
- Missing config file is now a startup **error** (previously silently ran on
  defaults).

### Removed

- `modal/` (Modal/cloudflared client), `run.py`, `setup.sh`,
  `manage_keys.py` (→ `qbert0g keys`), `example_client.py`
  (→ `examples/client.py`), `requirements.txt` (→ `pyproject.toml`).
