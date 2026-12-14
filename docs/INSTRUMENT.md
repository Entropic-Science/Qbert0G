# The instrument

This document describes what a draw from Qbert0G measures and how a raw draw
is compared with a reference. It is the one description of the instrument
(R39). The READMEs of qr-sampler and qr-llm-api, the evals setup guide and
analysis plan, and the thesis runbook point here and do not repeat it.

## 1. What a draw is, and the statistic

A token's draw is one read of `n` bytes from one source: a card (a Crypta
Labs Dragonfly) or a control. The engine's amplifier (`zscore_mean` in
qr-sampler) turns the bytes into one number `u` in (0, 1), and `u` picks the
token.

The **statistic** of a draw is the mean `M` of its `n` bytes. The amplifier
compares `M` with a reference mean and a standard error:

```
z = (M - ref_mean) / ref_se
u = Phi(z)            # clamped away from 0 and 1, as before
```

The **research draw** of qr-llm-evals is 25,600 bytes to the amplifier. Under
AES conditioning at 88 bits discarded (below) the server reads 81,920 raw
bytes to serve them. A study file without a conditioning block keeps 10,000
bytes. The key's `limits.max_bytes_per_request` default of 2 MiB holds the
raw bytes of such a draw.

## 2. The two paths

**Conditioned (`aes128`).** The raw read is cut into 16-byte blocks. Each
block is encrypted on its own with AES-128 under one public key (default
all zeros), and the first `(128 - discard_bits)` bits of each result are
served: 48 bits, 6 bytes, at the default of 80 bits discarded. There is no
chaining, no counter, no key renewal and no secret. This is the ANU QRNG
extractor without its chaining.

- What it can hear: whatever decides the exact value of a raw block. A
  different block gives an unrelated output.
- What it cannot hear: a shift of the raw byte mean as a shift of the served
  mean. The served bytes are uniform whatever the card's bias and drift, so
  the amplifier compares them with the ideal byte (mean 127.5, standard
  deviation `sqrt((256^2 - 1)/12)` = 73.900) and needs no reference of the
  card.

**Raw.** The raw bytes go to the amplifier as they were measured. A shift of
the raw byte mean reaches `M`, and so `u`, directly. The card is not an ideal
byte source: its mean is not 127.5 and it moves. Compared with the ideal byte,
`u` is skewed. A raw draw therefore names a reference of the card's own.

## 3. The three references

A raw request names one reference (`EntropyRequest.reference`, and
`qr_reference` in qr-sampler). Only Qbert0G computes them, because only the
server knows which card served a read at the moment it serves it, and only
the server sees every read of a card.

- **ideal**: nothing happens on the server. The engine compares with 127.5
  and `sqrt((256^2 - 1)/12)` = 73.900, the mean and standard deviation of one
  uniform byte. (Until December 2026 the engine's deviation was `255/sqrt(12)`
  = 73.612, which made every `z` 0.39% too large.) This is what raw meant
  before references existed, and what an old study file still means.
- **frozen**: the serving card's characterised baseline, from its version 2
  fingerprint:

  ```
  z_frozen = (M - byte_mean) / sd(n)
  ```

- **sliding**: the serving card's own recent reads. The window holds the last
  `W` reads of this card that came before this one and are not older than
  `window_max_age_s`. Each entry is `(time, n_i, M_i)`. With
  `N_w = sum(n_i)` and `mu_w = sum(n_i * M_i) / N_w`:

  ```
  se_sliding = sd(n) * sqrt(1 + n / N_w)
  z_sliding  = (M - mu_w) / se_sliding
  ```

  The second factor is the uncertainty of the window's own estimate (R32).
  The location comes from the window and the scale from the fingerprint: the
  scale is far more stable than the location, and a scale taken from the
  window would make `z` a Student variable.

`sd(n)`, the standard deviation of the mean of `n` raw bytes, is the measured
`draw_sd[n]` of the fingerprint when the card was characterised at that size,
and otherwise the model `byte_std / sqrt(n * byte_neff_factor)`, with
`byte_neff_factor = 1 / (1 + 2 * sum of the byte autocorrelation at lags 1 to
16)`. Either way every correlation inside a draw is in the scale.

The server sends the reference it applied (`ref_mean`, `ref_se`) and the
engine computes `u` from them. The amplifier is still `zscore_mean`, and the
raw path is the same call, the same route and the same amplifier as the
conditioned path and the controls.

## 4. What each reference can and cannot see

The choice between them, in the two sentences used wherever it is made (the
API docs, the owui valve, the evals panel and the thesis runbook):

> A frozen baseline sees a sustained push, and it also reads the card's drift as a push. A sliding baseline removes drift, and with it any push that lasts longer than the window.

In more detail:

| | sees | cannot see |
|---|---|---|
| ideal | everything that moves the raw mean | nothing is removed: the card's bias skews `u` before any push |
| frozen | a push of any length | the card's drift since characterisation, which it reads as a push |
| sliding | a push shorter than the window | a push longer than the window, which becomes part of the reference and fades |

Under no influence, `u` is uniform under frozen (while the fingerprint is
fresh) and under sliding. The characterisation report measures both.

## 5. The window

- **Causal.** A read is observed right after it is made, while the card's
  lock is still held, so the window is in the order of the reads. Both
  references of a read are computed from the window as it is, and only then
  is the read pushed. The current draw never enters its own reference.
- **What feeds it.** Every raw read of a tracked card, whoever asked: byte-path
  draws of any mode (a conditioned draw is observed on its raw bytes before
  AES), PurityService draws, the coherence monitor's reads, and dumps taken
  with `scripts/record_dump.py`. Nothing is ever read for the sake of the
  window.
- **Per card.** Each tracked source (`reference.sources`) has its own window.
  The reference of a draw always belongs to the card that served it.
- **Cold start.** After a start, until the window holds `W` reads, a request
  for `sliding` is served with the frozen reference: `ref_applied` is
  `frozen` and `ref_window_fill` is below `ref_window_draws`. `z_sliding` is
  still reported once the window holds one read.
- **How `W` is chosen.** `W` (`reference.window_draws`) and the age bound
  (`reference.window_max_age_s`) are server settings, never chosen per
  request. `scripts/characterise.py` recommends them: the longest averaging
  time at which the card's Allan deviation still follows the white-noise
  line within 25% becomes `window_max_age_s`, and that time times the
  expected feed rate of the card (reads per second) becomes `W`. A window
  should be long against a reply and a session and short against the drift;
  the report warns when it is shorter than one 30-minute session, because a
  push that lasts a session would then fade.
- **The feed rate matters.** `W` counts reads, and the age bound evicts old
  ones. When the card is read less often than `W / window_max_age_s` times a
  second, the window never fills and `sliding` stays on the frozen fallback.
  The coherence monitor alone reads each card once a second, so with
  `window_max_age_s: 3600` a `W` above 3,600 needs other traffic. Pass the
  feed rate the card will really have to `characterise.py --feed-rate`.

A study registers the `W` it expects; the readiness check compares it with the
server's.

## 6. Characterising a card, and when to do it again

The procedure is the same for `dragonfly-0` and `dragonfly-1` (R73). It runs
on the box, through the running daemon, with a key bound to the card or its
pool.

1. **Dumps.** `scripts/record_dump.py --device-id dragonfly-0 --bytes 1048576
   --every 60 --duration 86400 --out dumps/dragonfly-0_<date>.bin` takes one
   segment a minute for a day. Each segment is one fresh read; the manifest
   (`<out>.manifest.jsonl`) has one line per segment with its UTC time,
   offset, length and SHA-256. Back-to-back segments (`--every 0`) serve the
   fingerprint; segments spread over a day serve the drift. One day of
   minute segments serves both.
2. **Characterisation.** `scripts/characterise.py --manifest
   dumps/dragonfly-0_<date>.bin.manifest.jsonl --out characterisation/
   --firmware <version> --device-mode raw --feed-rate <reads per second>`
   writes, in a folder named by card, UTC date and version, the version 2
   fingerprint (`fingerprint.json`) and the report (`report.md`,
   `report.json`). The reference arithmetic is the server's own
   (`qbert0g.baseline`, `qbert0g.fingerprint`), so the numbers offline are
   the numbers the server would serve. The report holds:
   - the byte histogram, the share of ones, the byte mean and spread;
   - the correlation between neighbouring bits (lags 1, 2, 3, 4, 8) and
     bytes (lags 1 to 16), never across segment boundaries;
   - the min-entropy of a 16-byte block by two estimators in the manner of
     NIST SP 800-90B (most common value, and the most likely 16-byte path of
     an order-1 Markov model, both with 99% upper bounds on the
     probabilities); the lower is the estimate, and it is an upper bound on
     the true value. Half of it is compared with the 48 bits served per
     block;
   - the distribution of the draw's statistic at 4,800 and 12,800 bytes
     against the model value. The spread is pooled within segments, so drift
     between segments does not enter the scale;
   - the uniformity of `u` under AES (the dump conditioned offline), raw
     frozen and raw sliding (the window replayed in time order): the KS
     distance with its DKW margin;
   - the drift: the Allan deviation of the draw mean from one minute to a
     day, beside the white-noise line;
   - the recommended window (section 5);
   - when a frozen baseline is stale: the time after which the drift of the
     mean exceeds 0.0125 standard errors of the standard draw, the bend whose
     KS distance equals the thesis tolerance of 0.005;
   - the identity: firmware, device mode, date, the hashes of the dumps, the
     tool's version and commit.
3. **Installing.** Copy the fingerprint to the card's `fingerprint:` path,
   add the card to `reference.sources`, set `window_draws` and
   `window_max_age_s` from the report, and restart the daemon. A tracked
   source without a version 2 fingerprint stops the server at start.
4. **The positive control** (section 9) on the recorded dump.

Characterise a card again when the report's stale time has passed for a study
that uses the frozen reference, after a firmware or device-mode change, after
the card is moved or re-seated, and whenever the instrument check fails. A
fingerprint is frozen at load and never adapted while the server runs; its
SHA-256 is recorded with every draw that used it.

## 7. The controls

A control that a raw study compares with a card goes through the same
procedure on its own stream (R36). The resampled control (`prng_resample`)
and the Markov control (`prng_markov`) get a version 2 fingerprint fitted on
their own output, are listed in `reference.sources`, and have a window over
their own draws, in the order they arrive. In a raw study the quantum arm and
its matched control name the same reference.

Controls are keyed: a draw is a pure function of its key and the token's
position, and can be regenerated from its provenance record. Under ideal and
frozen, `u` of a regenerated draw is the same, so a control reply replays
exactly. Under **sliding**, `u` also depends on what the control served before,
so the bytes replay but a regenerated sample need not give the same reply.
`u` itself is always reproducible from the token record (section 8).

Arms whose bytes are made inside the engine (seeded, bent) are compared with
the ideal byte, their own baseline by construction. The bend of a bent arm is
defined in standard errors, so it means the same under every reference and
draw size.

## 8. What is recorded, and how to recompute `u`

**Per read**, in the provenance log, every raw read of a tracked source
carries, whatever was asked:

```json
"baseline": {"stat": 125.2031, "n": 12800, "sd": 0.6502,
             "z_frozen": -0.31, "z_sliding": 0.12,
             "window_fill": 4096, "window_bytes": 61440000,
             "window_mean": 125.1953, "fingerprint_sha256": "..."}
```

and, when a reference was asked,
`"reference": {"asked": "sliding", "applied": "sliding", "mean": ..., "se": ...}`.
Because every read is recorded with its statistic, the sliding reference of
any draw can be recomputed offline from the log. A composite read (profile
inputs, the coherence pair) puts `baseline` in each tracked input's fact.

**Per response**, `EntropyResponse` carries `ref_applied`, `ref_stat`,
`ref_mean`, `ref_se`, `z_frozen`, `z_sliding`, `has_sliding`,
`ref_fingerprint_sha256`, `ref_window_draws`, `ref_window_fill` and
`ref_window_bytes`. The statistic and both `z` are filled on every raw read of
a tracked source, ideal included; `ref_mean` and `ref_se` only when frozen or
sliding was asked.

**Per token**, qr-sampler's token record and token log row carry the card
(`entropy_device`), `sample_mean` and `sample_count`, `ref_kind`,
`ref_applied`, `ref_mean`, `ref_se`, both `z_frozen` and `z_sliding`, the
fingerprint's hash, `W` and the fill, and `keying` on a control. A study can
be read under the other reference afterwards at no cost.

**Recomputing `u`** from the token record alone:

```
u = Phi((sample_mean - ref_mean) / ref_se)     # clamped as the amplifier clamps
```

## 9. The instrument's positive control

`scripts/instrument_check.py` (R76) takes a recorded stream (a
`record_dump.py` manifest and the card's fingerprint) or a synthetic one,
bends a run of draws by a known number of standard errors, and runs the bent
and the unbent stream through the server's tracker. Both streams share every
unbent byte, so the observed shift of a draw, `z(bent) - z(unbent)`, is the
instrument alone.

- Under frozen, every bent draw shifts by the bend.
- Under sliding, with equal draw sizes and a full window, the draw `k` draws
  after the bend began shifts by `bend * (1 - min(k, W) / W) / sqrt(1 + 1/W)`:
  a bend shorter than the window is recovered almost whole, and one longer
  than the window fades to zero at that rate.

The tool prints predicted against observed and fails when any draw is further
from its prediction than `0.001 + 0.01 * |bend|` standard errors.

## Before a study: the throughput check

`scripts/throughput_check.py` answers how many bytes can stand behind a token
without the cards slowing generation or one token falling back (R42-R45). It
has two commands. Both take the conditioning a study registers
(`--discard-bits`, `--key`) and draw sizes that are whole numbers of blocks.

`reads` draws directly from the daemon: for each draw size, raw and
conditioned, one reader on each card alone, one on every card at once, and
one on the uniform PRNG control. It reports the latency of a draw (median,
95th and 99th percentile, largest) and the bytes per second. A reader is
paced at a token rate (`--rate`, 15 per second by default) or sends as fast
as it is answered (`--rate 0`). `--readers-per-card 2 3 4` adds layouts with
that many readers on every card at once, for a study whose quantum replies
share a card: draws on one card are served one behind the other, so a draw
then also waits for the others. The keys come from the environment
(`QBERT0G_API_KEY` for the cards' pool, `QBERT0G_CONTROL_KEY` for the
control).

`streams` generates through the engine. A study keeps a few replies in flight
at once, some on the cards and the others on the control, which is served
over the same route and reads no card. Such a mix is written `q+c`: `2+3` is
two card replies beside three control replies, `0+4` the control alone, which
gives the engine's own curve. Every stream sends one reply after the other
with the request a study sends (a streamed chat completion with the token
log), for the length of a cell (`--seconds`, and `--min-card-tokens` to keep
a cell open until every card stream has that many tokens). From the engine's
token logs (`--token-log-dir`) the tool reads the fallback tokens, the time
between tokens and the card that served each card reply. A cell passes when:

- no request failed and every token log was read,
- no token fell back,
- every card reply was served by one card, and no card held more than its
  even share of the card replies at once (one each when the mix has no more
  card replies than there are cards; two each for `4+4` on two cards),
- the card streams kept the control streams' tokens per second within 5%
  (`--margin`),
- its streams kept, within the same margin, the tokens per second of the same
  mix at the smallest draw size of the run.

The last comparison is the one that finds a draw that is too large. The
engine samples the replies of a batch in one step and waits for the slowest
draw of the batch, so a card draw slows the control replies beside it as much
as its own: on the box the two kinds stayed within 0.3% of each other at
every draw size while both slowed together. Give the run the standard draw
size as its smallest.

For each mix the largest draw size that passed is named. `--window-s` also
reports a cell in windows of time, for a long run at one point. Keep the
streams of a mix within the engine's `--max-num-seqs`: beyond it replies wait
in the engine's queue, and the sum of the streams' rates overstates the total.

The records are `throughput_reads_<UTC>.json` and
`throughput_streams_<UTC>.json` (with one line per reply in
`throughput_streams_<UTC>.replies.jsonl`); both note any other traffic on the
engine. The registered draw size of a study is one that passed at the mix the
study runs.
