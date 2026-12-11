# qr-server deployment — the shared entropy daemon config

This directory holds the Qbert0G side of the **box-level "self-containment"
qr-server profile**: ONE `qbert0g` daemon owning both Dragonfly cards, serving
every on-box client (the shared qr-sampler vLLM, qthought's broker, owui, any
future external caller) on `/run/qbert0g/qbert0g.sock`.

**CANONICAL PAIRING RULE:** `qbert0g.config.yaml.example` here is kept
**byte-identical** to
`qr-sampler/deployments/qr-server/qbert0g.config.yaml.example` (the qr-server
profile consumes it). Edit both together and verify with a file diff. The full
profile (systemd units, vLLM env, install steps, topology) lives in the
qr-sampler copy's `README.md`; this file covers only what the daemon operator
needs.

## Provisioning API keys

Created with `qbert0g keys create`; keys bind to any source id (device,
control, profile, or pool of cards). The engine's key binds to the pool
`dragonfly`, so each reply is served by one card from its first token to its
last and two replies at once may get the two cards. qthought stays on one card
by binding to it. The PRNG study keys bind to the seeded control sources:

```bash
# Draw keys:
qbert0g keys create --name qr-sampler --device dragonfly --max-bytes 2097152
qbert0g keys create --name qthought   --device dragonfly-0
qbert0g keys create --name external   --device dragonfly --max-bytes 2097152
# An existing engine key moves to the pool with:
#   qbert0g keys update --id <key id> --device dragonfly

# PRNG-vs-QRNG study lanes (qr-llm-research) — bound to the `controls:`
# entries in qbert0g.config.yaml. Draws through these keys produce
# `kind: "prng"` provenance records — loudly pseudorandom, never laundered.
qbert0g keys create --name qr-sampler-prng-uniform --device prng_uniform
qbert0g keys create --name qr-sampler-prng-markov  --device prng_markov
qbert0g keys create --name qr-sampler-prng-resample --device prng_resample
```

The study keys are pasted into the shared vLLM's
`QR_ENTROPY_SOURCE_INSTANCES` (`qbert_prng_uniform` / `qbert_prng_markov` /
`qbert_prng_resample` instances in `qr-server.env` — see the qr-sampler
profile README).

Both cards serve draws through the pool and both stay in the coherence pair.
A card that fails in the middle of a reply is not replaced by the other: the
reply's next draws are `UNAVAILABLE` and the engine falls back with a label.

## `prng_markov` prerequisite — fit the model first (operator step)

The `prng_markov` control loads an order-1 byte Markov model (npz) at daemon
**startup** — config parsing alone does not require the file, starting the
server does. Fit it from raw dragonfly-0 dumps before enabling the control:

```bash
python scripts/fit_markov.py --device-id dragonfly-0 \
    --out /etc/qthought/models/dragonfly-0_markov_v1.npz dump1.bin [dump2.bin ...]
```

The script prints a model-vs-dumps fingerprint summary (byte mean, per-bit
P(1), lag-1 byte correlation) side by side — eyeball the fit before use. The
model must validate (row-stochastic within 1e-9) or the daemon refuses to
start. Until the npz exists, comment out the `prng_markov` control (and skip
its key).

## `prng_resample` prerequisite — record the pool first (operator step)

The `prng_resample` control serves seeded-PRNG-chosen contiguous windows of a
frozen raw dump of dragonfly-0. Record it **through the running daemon** (it
must stay the only reader of the device nodes), with a key bound to
dragonfly-0:

```bash
QBERT0G_API_KEY=<a dragonfly-0 key> python scripts/record_pool.py \
    --device-id dragonfly-0 --bytes 268435456 \
    --out /var/lib/qbert0g/pools/dragonfly-0_pool_v1.bin
```

The script prints the pool's sha256; the daemon recomputes it at startup and
writes it into every provenance fact of the control. Pools are frozen: the
script refuses to overwrite one. The pool does not follow later device drift,
so re-record under a new name (and update `pool:`) between study runs. Until
the pool exists, comment out the `prng_resample` control (and skip its key).

## Per-request conditioning (`aes128`)

With `conditioning.allow_request: true` (the default) a byte-path caller may
ask for AES-128 conditioned bytes instead of raw ones by sending
`qr-conditioning: aes128` (plus optional `qr-conditioning-key` and
`qr-conditioning-discard-bits`) in its gRPC metadata. Each 16-byte raw block
is encrypted on its own under the public key (default zeros) and the first
48 bits of each result are served (80 bits discarded by default; 64 to 120 in
whole bytes). qr-sampler does this from its `qr_conditioning_*` request keys.
Nothing changes for callers that send no header. The discard was sized for
the cards' mode 1 (`post_processing: raw`). To replay a served read from its
provenance record, or to see what a raw dump looks like to a z-score sampler
under AES:

```bash
python scripts/conditioning_check.py replay /var/lib/qbert0g/provenance.jsonl --line -1
python scripts/conditioning_check.py stats dump.bin --resample-seed 0x13198a2e03707344a4093822299f31d0
```

## `provenance.strict: true` — recommended for study runs

For PRNG-vs-QRNG study sessions set `provenance.strict: true` in the deployed
config: a provenance write failure then **fails the draw** instead of
logging-and-serving, so a study arm can never contain unattributable bytes.
The example ships `strict: false` (availability over auditability for
day-to-day serving).

## Provenance retention

The provenance log is an audit trail, not an input: no service reads it back.
It answers three questions after the fact. Which source, key and device health
stood behind a served block? Was any pseudorandom or conditioned data involved
(`kind`, `conditioning`)? Can a control's block be regenerated byte for byte
(`keying`, `seed` or `control_seed`, `reply_id` or `nonce`, `position`,
`pool_sha256`, `window_offset`)? A quantum block
itself is never stored, so old records of quantum reads cannot reproduce
anything; they only document that the read happened.

The log is therefore bounded by `provenance.max_bytes` and
`provenance.keep_files` (256 MiB and 3 archives by default, 1 GiB in total).
The live file is `provenance.jsonl`; `provenance.jsonl.1` is the newest
archive. Records older than that window are dropped. For a study run whose
records must all survive, set `max_bytes: 0` for the duration and copy the
file away afterwards. Archives can be deleted at any time; the daemon does not
need them.
