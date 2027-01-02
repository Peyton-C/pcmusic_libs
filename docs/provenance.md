# Provenance
`pcmusic.provenance` detects whether stems share mixture phase from source separation, and flags localized separated grafts or samples. Like `pcmusic.qa`, pcmusic measures and emits provisional verdicts and reason codes while the caller decides what to do with a flag. It needs numpy and SciPy, and the file entry points need FFmpeg.

## Entry points
| Function | What |
| --- | --- |
| `detect_standalone(candidate, mix, rate, *, candidate_name, align_drift)` | Test one stem array against a reference mix array with drift-aware alignment, validity gates, confounder checks and localized graft detection |
| `detect_paired(stem_a, stem_b, rate, *, mix, muxed, names, roles)` | Test two stems, preserving container timestamps when `muxed=True`, anchoring to `mix` when given, or scanning lag over +/-60 ms |
| `detect_stem_set(stems, rate, *, stream0_mix, reference_mix, roles)` | Build the full pairwise matrix from named stems, with pairwise static-leak re-scoring and a stream-0 sum check; two-stem sets route through paired mode |
| `analyze_standalone(candidate_path, mix_path, *, rate, start, duration, ffmpeg)` | File wrapper for `detect_standalone`, shifting timestamps into the source file timeline |
| `analyze_paired(path_a, path_b, *, mix_path, rate, start, duration, ffmpeg)` | File wrapper for loose pairs |
| `analyze_muxed_pair(path, *, stream_a, stream_b, mix_stream, reference_mix_path, rate, start, duration, ffmpeg)` | File wrapper for two streams in one muxed container, preserving `start_time` offsets |
| `analyze_stem_file(path, *, reference_mix_path, rate, start, duration, ffmpeg)` | Read a `.stem.mp4` via `pcmusic.stemfile`, keeping manifest slot names and container `start_time` offsets without assuming fixed D/B/O/V order |
| `check(doc)` | Validate a serialized `pcmusic.provenance` JSON document |

## Modes and verdicts
Every call returns a `ProvenanceResult` whose `to_dict()` emits a versioned JSON document (`schema: "pcmusic.provenance"`, `version: 2`, `estimator_version: "2.0.0"`). Verdicts are always `likely_separated`, `likely_real` or `inconclusive`, paired with machine-readable `reason_codes`. Unmeasured numeric values serialize as JSON `null`, never `0`, `NaN` or `Inf`. Non-finite input samples raise `ValueError`.

In standalone mode, pcmusic resamples to 16 kHz, tracks local delay and warps out clock drift per contiguous segment, then alternates for two iterations between a 9-bin smoothed complex transfer function `H(f)` and a per-frame broadband scalar `g(t)` over 200 to 6,990 Hz on 50%-overlapping 1,600-sample Hann frames. Primary signals are signed energy-weighted `pa_wk` (`ratio < 0.35`, 1,000 to 6,990 Hz), side-energy-gated `wk_side`, and unweighted weak-bin cosine `pa_wk_unw` with its 4-band dynamics counterpart `pa_wk_unw_multiband` and per-bin median static-leak residual `pa_wk_deleak_cos2`. Unweighted scoring prevents cleanly separated loud transients from hiding mixture phase in quieter bins, while `pa_wk_deleak_cos2` exempts independent stems and delayed acoustic bleed. `pa_str` (`ratio > 1.5`) and `wk_low` (80 to 400 Hz) are diagnostics only.

To localize short grafts and separated samples without refitting `H(f)` on short windows, pcmusic pools frame numerators and denominators over 2.5 s sliding windows inside each aligned segment, takes the union of contiguous flagged windows and trims clean margins. `min_detectable_graft_seconds` states the 2.0 s target minimum length (provisional pending grouped-by-song calibration).

In paired mode without a reference mix, pcmusic never emits `likely_real` or `likely_separated`: it emits `inconclusive` with `no_shared_audio`, `borderline_shared_audio`, `shared_audio` or `localized_shared_phase`. Supply `mix` to anchor both stems and confirm separation via standalone residual tests.

In stem-set mode, pcmusic builds the full pairwise matrix keyed by manifest slot names, combining energy-weighted `pa` with unweighted `pa_unw` and pairwise static-leak `L(f)` re-scoring (`pa_leak_rescored` and `pa_unw_leak_rescored`) so shared dry buses and bus folds report `shared_bus_or_bleed` rather than `likely_separated`. When stream 0 is a synthesized sum of the stems (`stream0_is_stem_sum`), pcmusic records `synthesized_stream0_mix` and does not double-count stream-0 standalone tests against the pairwise matrix.

## Provisional thresholds and gates
These thresholds are provisional pending grouped-by-song calibration on provenance-labeled splits.

| Gate or threshold | Value | Purpose |
| --- | --- | --- |
| Alignment coherence | `>= 0.32` abs, `>= 0.90` global/2 s | Reject drifted, offset or unrelated audio before scoring |
| Coherent coverage | `>= 0.80` of active candidate time | Prevent partial alignment from issuing whole-file `likely_real` |
| Residual and weak-bin share | `>= 0.03` residual, `>= 0.0015` weak share | Reject `candidate == mix`, remastered/clipped mix copies and noise-only residuals |
| Support | `>= 2.0 s` active, `N_eff >= 20` (15 for side/pairs) | Reject sparse vocals and low-frequency sidelobe artifacts |
| Standalone verdict band | `<= 0.12` real, `>= 0.30` separated | Hold `0.12` to `0.30` as `inconclusive` gray zone |
| Standalone unweighted weak bins | `> 0.08` (`4b > 0.06`, `cos2 > 0.515`) blocks real; `>= 0.28` (`4b >= 0.24`, `cos2 >= 0.535`, `leak >= 0.02`) separated | Catch high-SDR complex-mask outputs diluted by quadratic weighting while exempting delayed acoustic bleed and static bleed |
| Pairwise unweighted | `<= 0.08` clean; `>= 0.14` (`pa >= 0.05`, `unw_leak >= 0.05`) elevated | Recover high-SDR multi-stem pairs without triggering on static bus folds |
| Static-leak re-score | `>= 0.06` standalone, `>= 0.08` pairs | Separate static zero-lag bleed, DIY subtraction and shared buses from neural masks |
| 4-band dynamics diagnostic | drop `>= 0.06` with `4b < 0.22` | Flag causal multiband compression and de-essing as `inconclusive` |

## Schema
| Field | Type | Meaning |
| --- | --- | --- |
| `schema` | string | Always `pcmusic.provenance` |
| `version` | integer | Schema version, currently `2` (`check()` accepts `1` and `2`) |
| `estimator_version` | string | Estimator version, currently `2.0.0` |
| `mode` | string | `standalone`, `paired` or `stem_set` |
| `verdict` | string | `likely_separated`, `likely_real` or `inconclusive` |
| `reason_codes` | list of string | Machine-readable reasons behind the verdict |
| `role_mapping` | object | Input or manifest slot name mapped to inferred role (`drums`, `bass`, `other`, `vocals`, `candidate` or `unknown`) |
| `reference` | object or null | Reference mix identity, stream metadata and optional `excerpt_start` / `excerpt_duration` |
| `alignment` | object or null | Overall coherence, `coverage`, `ambiguous` flag and per-segment offset, drift in ppm and coherence |
| `measurements` | object | Signed measurements, unweighted companions (`pa_wk_unw`, `wk_side_unw`, `pa_wk_unw_multiband`, `pa_wk_deleak_cos2`, `pa_unw`, `pa_side_unw`, `pa_unw_leak_rescored`), diagnostics (`pa_leak_rescored`, `pa_wk_multiband`) and support counts, with `null` where unmeasured |
| `confounders` | object | Boolean flags for validity gates and confounders |
| `min_detectable_graft_seconds` | number | Target minimum detectable localized graft length in seconds |
| `sections` | list of object | Timestamped `[start, end]` spans with `verdict`, `n_eff` and `reason_codes`; standalone sections carry `pa_wk`, `wk_side` and `pa_wk_leak_rescored`, while paired and stem-set sections carry `pa`, `pa_side` and optional `pair` or `stem` labels |
