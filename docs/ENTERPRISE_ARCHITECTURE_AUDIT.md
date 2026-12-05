# Sweep enterprise architecture audit

Baseline audit: 2026-10-28, runtime `3ae1258be`. Updated: 2026-12-04.
Current verified desktop runtime: `26f846bf3`. Status: **Partially implemented**
(Phase 0). Governing requirements: [master directive](directives/SWEEP_ENTERPRISE_MASTER.md)
and [resource directive](directives/SWEEP_IMPLEMENTATION_RESOURCES.md).

## Scope and evidence

Ran `python scripts/audit_codebase.py` against the accessible working tree. It
parsed **729 first-party Python files**, with **zero syntax errors**, and counted
45 TypeScript, 10 C++ and seven header files. It excludes vendor trees, model
assets, environments and generated output. This is a structural inventory, not
a line-by-line security review or proof that every module works. The working
tree contains unrelated user experiments; neither those nor their results were
changed or certified by this audit. No new dependencies or datasets were installed.

Reviewed the desktop routing, task/result persistence, document parsing, OCR,
build configuration, host identity store and existing architecture/release
evidence. The earlier [architecture map](ARCHITECTURE.md),
[companion requirements](PRODUCT_REQUIREMENTS.md) and
[continuation evidence](DEVELOPMENT_STATE.md) remain relevant. Unreviewed optional
models, native implementations, vendor code and all independent HTTP clients
remain in the security/dependency audit backlog.

## Existing dependency map

```text
Windows Start menu / shortcut -> bundled Python -> native Qt dock
  chat.py + followups.py -> runtime.CAPABILITIES (19 routes)
    approval + file grants -> TaskStore -> one QProcess worker
      desktop commands -> sweep parser / skills / applications
      documents + data -> data_tools (stdlib, pypdf); images -> local OCR
      conversation + image descriptions -> installed local model service
      requested public web -> app search / HTTP / extraction / research
    result validation -> atomic saved evidence -> chat/history/export/recovery

Optional source-only text host:
  authenticated API -> SQLite identities -> FairComputePool -> local model worker

Other optional systems (not one integrated production agent):
  companion planner/tools/memory; cognition; sweep_cognitive; sweep_neural_mesh
  services/intelligence -> model assets / optional inference frameworks
```

The desktop does not require a browser UI, API server or participating peers.
Its Windows build excludes Torch, TensorFlow, Transformers, mesh training/full
orchestration and the numeric/data-science stack. The Nov28 release bundles a
nine-module, standard-library-only mesh subset for bounded deterministic formal
logic, with no trained weights. Python package base dependencies still include
NumPy/Pandas/SciPy/scikit-learn: source installation and the frozen payload have
different footprints. Do not infer an installed feature from an optional extra.

## Module inventory and reuse decisions

Counts include tests and experiments beneath each component.

| Component | Python files | Existing role and enterprise decision |
| --- | ---: | --- |
| `sweep` | 39 | Native shell, command intent, task/result contracts, adapters and dataset helpers. Extend this production entry path. |
| `app` | 38 | Optional FastAPI search/research/extraction/evidence, bounded public HTTP. Reuse reviewed transport for permitted trade sources. |
| `companion` | 139 | API, agents/tools/memory, fair compute and authenticated host. Reuse narrow contracts; do not expose legacy tools through the new host. |
| `cognition` | 45 | Claim/evidence reasoning and JSONL stores. Reuse concepts after compatibility review; no automatic migration of personal memory. |
| `sweep_cognitive` | 37 | Experimental routing, executive state and learning. Separate from desktop task execution. |
| `sweep_neural_mesh` | 251 | Graph/neuron/model/training experiments. Bounded cache repairs exist; not distributed enterprise orchestration. |
| `services` | 21 | Optional model discovery/loading and intelligence adapters. Lazy, explicit adapters only. |
| `sweep_core` | 17 | Optional native/audio/vision support. Not a prerequisite for TradeOps. |
| Evaluation families | 89 | `benchmarks` 48, `sweep_benchmark` 14, `graph_benchmark` 12, `neural_eval` 12, `evaluation` 3. Preserve provenance; none establishes TradeOps accuracy. |
| Root/tests/scripts | 53 | Three root modules, 34 root test files, 16 scripts, including native packaging and structural audit. |
| Other source/assets | — | TypeScript remnants, C++/headers, models and vendored frameworks. Preserve pending provenance/dependency review. |

`pyproject.toml` declares Python >=3.12, FastAPI/Pydantic/httpx and optional
desktop/browser/model extras. Native UI uses PySide6 Essentials; PyInstaller
builds a per-user Windows installer. The existing desktop adapter reads PDF,
DOCX and text, plus bounded CSV/TSV/JSON/JSONL/SQLite. It hashes original file
bytes and returns PDF page text. Windows OCR currently returns text, not word
regions. Neither adapter provides the complete TradeOps field schema.

## Feature-status matrix

Statuses refer to the specifically described scope, not an entire product.

| Capability | Status | Evidence and remaining boundary |
| --- | --- | --- |
| Native dock, installer, chat history, recovery UI | Implemented and tested | Dec3 floating-notch source/package/installed flows passed; upgrade preserved 60 personal files. Actual frozen GUI open/fold smoke passed. Exact Goldfish parity and user design acceptance remain unverified. |
| Local conversational inference | Implemented and tested | Nov28 installed casual chat: first preview 2.05 s / total 5.90 s with the model already loaded; source cold sample 25.11 s / 28.24 s. Prose/action guards and private-lookup routing tested. General conversation quality and cold latency remain limitations. |
| Basic desktop launch / named browser URLs | Implemented and tested | Prior installed launch/intent tests; no general observe-act-verify agent. |
| Bounded PDF/DOCX/text/data ingestion | Implemented and tested | Real packaged workers; page text and original hashes; limited formats and extraction. |
| Image OCR | Implemented and tested | Packaged synthetic image text read locally; no layout/table accuracy benchmark. |
| On-demand screen text | Implemented and tested | Nov28 packaged/installed workers: primary display once, approval, local OCR, discarded screenshot and saved-text follow-up. Installed OCR 1.66 s on a synthetic fixture; no continuous perception or arbitrary UI control. |
| Multi-document conversation comparison | Partially implemented | Up to four same-chat sources, saved excerpts; no deterministic shipment reconciliation. |
| Task approvals, cancellation, manual dependency recovery | Implemented and tested | Immutable retry requests and explicit source selection; not a general durable DAG. |
| Shared-host text processing | Partially implemented | Auth/owner queues and two local test users; no native pairing or multi-machine TLS test. |
| Neural-mesh / broad OSINT integration | Partially implemented | Compact formal reasoning now embedded; broader source experiments and optional catalogs remain separate. Nineteen desktop routes are not 120 operational research tools. |
| Compact companion reasoning and resource budgets | Implemented and tested | Nov28 packaged/installed bounded exact grammar through existing mesh; stdlib-only lazy imports and 18,396 deductions checked independently. Installed formal example 0.69 s. Balanced/Quiet budgets measured on two warm samples each; inference RAM remains about 2.1 GiB. Trained generators lack companion-quality evaluation. |
| Versioned document snapshots / exact references | Implemented and tested | Source-only `sweep.documents`; 186 focused checks including existing adapters. No native route or workspace authority yet. |
| Enterprise workspace/tenant storage | Planned | Conversation scoping and host identities are not document tenancy. |
| TradeOps structured fields, reconciliation, corrections | Planned | Needs source-linked contracts, decimal rules, matching and explicit uncertainty. |
| Side-by-side document review / CSV and Excel report | Planned | Existing source dialogs and CSV artifacts are only reusable building blocks. |
| Enterprise cloud routing, budgets, metering | Planned | Desktop is local by default; future opt-in route requires permission and cost enforcement. |
| Vision / TestLab / Evidence products | Planned | Existing image/evidence primitives and fixtures do not constitute these modules. |
| Representative customer pilot | Blocked | No authorized customer corpus, confirmed pilot participant or measured demand recorded. Independent development can continue. |
| Commercial security/reliable updates/billing | Planned | Current installer unsigned; no certified controls or verified commercial readiness. |

## Baseline performance and operating costs

The following table preserves the Oct28 audit baseline; newer Nov28 observations
and Dec2 startup verification are in [the release record](evaluations/companion-release-2026-11-28.json)
and [continuation state](DEVELOPMENT_STATE.md). These are not controlled comparisons.

Hardware queried Oct28: Intel Core i5-1335U, 10 physical cores / 12 logical
processors, 16,876,888,064 bytes reported physical memory (about 15.72 GiB).
Local inference measurements below are CPU runs; GPU suitability was not assessed.

| Observation | Actual result | Interpretation |
| --- | --- | --- |
| Current packaged greeting, one sample | 24.14 s total; five previews | No claim of a latency improvement. |
| Current packaged calculator/data/text/PDF/DOCX/OCR | 1.70 / 1.35 / 0.78 / 1.12 / 0.65 / 2.02 s | Small synthetic smoke fixtures, not a throughput benchmark. |
| Installed recovery chain | 3.14 s, two approvals, two output rows | Recovered CSV cleanup then JSON conversion; original bytes preserved. |
| Earlier Oct18 cold/warm first text | 14.14 / 2.69 s | Historical samples, not percentiles or current service guarantees. |
| Earlier model allocation | About 2.16 GB | Model allocation, not total application RAM. |
| New installer | 126,040,375 bytes | Python/runtime bundled, model weights excluded. |
| Monetary cost / idle RSS / p95 / concurrent throughput | Not measured | No unit economics, total-memory or capacity claim yet. |

Release checks and older measurements are recorded in the continuation state.
Cloud charges were not incurred for this work. Local execution still has hardware,
electricity and support costs; it must not be described as having zero cost.

## Technical debt, security gaps and missing validation

1. **Storage and authority:** personal history/tasks are local plaintext. Existing
   same-chat validation is useful but not project membership or tenant isolation.
   Host SQLite credentials authenticate text clients, not enterprise document access.
   Add workspace ownership tests before allowing shared document storage.
2. **Untrusted documents:** bounded file reads, PDF decompression limits and XML
   entity rejection exist. OCR/table extraction, MIME/signature mismatch policy,
   archive traversal coverage, malware scanning and OS-enforced resource isolation
   need explicit end-to-end tests. A worker subprocess is not an OS sandbox.
3. **External content/actions:** desktop adapters enforce approvals and grants;
   the public HTTP gateway checks targets/redirects. Other optional clients need
   coverage. Imported instructions must never gain action authority. Business
   edits/submissions/messages require a reviewed exact action, not generic trust.
4. **Durability:** completion saves result before success; retries are new tasks.
   There is no transaction spanning task/result files, project migration, general
   dependency graph, idempotency ledger or crash-safe shared-host job recovery.
5. **Extraction accuracy:** no shipment gold corpus, calibrated field confidence,
   deterministic discrepancy metrics or human correction ledger. Model comparison
   prose cannot substitute for validated source-linked fields and arithmetic.
6. **Overlapping infrastructure:** multiple agent, memory, routing and evaluation
   systems. Extend the production task boundary; do not introduce another agent
   framework to achieve a two-document deterministic comparison.
7. **Distribution/dependencies:** unsigned Windows-only release, wide optional
   dependency ranges, model/license provenance and transitive vulnerability review
   outstanding. Old capability checks failed for absent optional math/graph/vision/
   NLP libraries; this audit does not report an all-suite pass.
8. **Performance:** cold model delay, full process-tree RAM, idle footprint, failure
   recovery and realistic file-size scaling need reproducible baselines. Keep heavy
   parsers outside idle UI imports; do not load a model for arithmetic reconciliation.

## Proposed changes and migration boundaries

| Decision | Rationale | Migration / approval boundary |
| --- | --- | --- |
| Add versioned document/field/source schemas beside existing adapters | Keep page provenance and validate before saving | Additive first; retain old result readers and test old histories. |
| Add local workspace storage through the current task boundary | Explicit ownership, document versions and corrections | Design schema/versioning, backup and rollback before migrating any personal data. |
| Separate TradeOps pure rules from Qt/provider code | Decimal arithmetic and matching independently testable | New opt-in capability; preserve generic companion commands. |
| Add source navigation and review panel in native shell | Click discrepancy to actual document/page | Keep dock interaction; no browser host, automatic form submissions or decorative controls. |
| Evaluate layout parser only against existing extraction baseline | Better tables/regions may justify a heavier optional worker | Verify software/model rights and memory/latency before dependency or weight adoption. |
| Retain current orchestration for first slice | Existing approvals/retries/results work and are lightweight | LangGraph comparison below; no framework migration now. |
| Defer peer document processing | No established tenant/OS boundary | No confidential files to untrusted peers; host pairing remains optional. |

LangGraph's official documentation describes durable state and human interrupts;
these may help later branching workflows. The current small sequential workflow
already has tested approvals, isolated worker execution and explicit recovery.
**Decision:** defer adoption until a measured failure/recovery requirement cannot
be served cleanly by those contracts. Package compatibility and migration cost
have not been tested. [Official LangGraph README](https://github.com/langchain-ai/langgraph#why-use-langgraph)
supports the feature comparison, not a performance claim for Sweep.

## Next acceptance gate

Follow the user's companion-first priority in [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md).
The Dec3 floating-notch source/package/installed gate passed. Keep the user's
Goldfish-inspired native UI priority ahead of the other backlog, using the five
supplied screenshots and subsequent feedback. Functional checks and compositor
measurements do not establish exact reference parity or user design acceptance.
After that UI priority, resume requested Tor/source tracing and the enterprise
sequence. Initial TradeOps, threat and evaluation contracts are now recorded;
source-only versioned snapshots and exact references reuse the local
reader without migration. Next add workspace ownership and correction/version
storage, with boundary and rollback tests before native integration. Every field
must retain evidence or explicitly report missing/ambiguous.
No pilot/commercial readiness claim until the remaining security, representative
data, performance and deployment gates have measured evidence.


## Native glass material decision (2026-12-02)

Historical large-panel implementation, superseded by the Dec3 structure below.

Reference: Goldfish’s public [aquarium dock demonstration](https://goldfish.sh/)
and [chat interaction guide](https://docs.goldfish.sh/guides/chat/) were inspected.
The installed reference could not be independently inspected because the Computer
Use native pipe was unavailable after the documented recovery sequence. This is
an inspired native implementation, not evidence of exact visual parity.

Reuse PySide6 Widgets, existing task/permission boundaries and one dock. No web
host, new dependency, copied brand assets or model download. The dock uses a
260×32 collapsed bar, a 560×460 default expanded view (existing saved sizes remain),
finite OutCubic geometry/opacity transitions, a compact composer and original
vector controls. User text bubbles resize with the viewport; task results retain
source, artifact, permission and recovery controls. No idle animation loop;
worker event polling runs only during active work.

An initial near-opaque dark candidate was rejected by the user. Testing also
showed the documented default DWM system backdrop hid the underlying colors.
The corrected material uses native low-tint acrylic plus translucent Qt painting,
not a captured/blurred desktop bitmap. The isolated Windows adapter uses
[SetWindowCompositionAttribute](https://learn.microsoft.com/en-us/windows/win32/dwm/setwindowcompositionattribute)
and its accent policy, whose use in native window materials was checked against
[Tauri's primary implementation](https://github.com/tauri-apps/window-vibrancy/blob/dev/src/windows.rs).
Microsoft does not recommend that compatibility API as a stable SDK contract;
therefore it is capability/version guarded (Windows build 17763+), with a solid
fallback on failure. Windows high contrast and reduced-transparency settings,
and Sweep's own reduced-transparency choice, disable it. No Tauri dependency or
library code is bundled. High contrast uses the system palette.

On Windows build 26200, the real compositor test placed a synthetic color/stripe
fixture behind the dock. Stripe contrast fell from 127.65 to 0.80, while two
background color regions remained distinguishable (RGB distance 86). This
checks blur and visible translucency, rather than treating an accepted API call
as proof. It is a single-machine check, not broad Windows compatibility or GPU
performance certification. `scripts/verify_dock_appearance.py --compositor`
reproduces the isolated test; its capture is test-only. Five-second idle samples
reported 0.052% expanded and 0.026% collapsed total-machine CPU for the Sweep
process; DWM/GPU work is not included. Packaged validation is tracked in the
continuation state.

## Floating notch decision (2026-12-03)

The user's five screenshots are the visual acceptance reference: minimal resting
notch, small hover strip, input above the conversation, independently floating
outlined assistant/orange user bubbles, and upward collapse motion. Rechecked
Goldfish's [chat guide](https://docs.goldfish.sh/guides/chat/), public homepage and
[tutorial index](https://docs.goldfish.sh/guides/video-tutorials/). Exact native
animation timings were not independently measured. Sweep retains its original
owl and vector assets, with a new amber/cream glossy treatment.

Reuse the task engine, transcript and Qt Widgets. `desktop.notch` contains only
the native shell. It adds one owned tool window for the composer: Windows acrylic
ignored the original nonrectangular mask and blurred the whole message rectangle.
The message overlay now has no compositor backdrop, and its native hit region is
the union of visible message surfaces and scrollbar. The notch follows the overlay
on move/show/hide, including screen-capture hiding. Empty gaps pass input through;
selection, links, artifact/recovery controls and scrolling remain available.

Finite open/fold motion translates messages behind the notch without reflowing
them. Hover reveals controls without focusing the input. Old large-panel sizes
are left in settings but new notch dimensions use separate keys. No history/data
migration, dependency, model download or idle rendering loop. Task cards show real
worker status; no invented reasoning trace or progress percentage. Conversation
copy is available from the bubble context menu and native text selection.

Initial source gate: 103 focused tests passed. Native compositor gap comparison
had RGB difference 0 from the uncovered synthetic desktop. Notch stripe contrast
fell from 98.34 to 0.59 with acrylic. Five-second samples measured 0.026% expanded
and 0.078% collapsed total-machine CPU; no worker/mask timer remained active.
These exclude DWM/GPU cost. `scripts/verify_notch_appearance.py --compositor`
reproduces the new check; Dec2's script/evidence belongs to its historical revision.
Broad regression and release validation are tracked in DEVELOPMENT_STATE.md.

The live launch gate also exposed the existing 1.5-second observation timeout:
Character Map's actual window appeared after 1.669 seconds in a bounded probe.
The default now uses the existing three-second maximum. Unobserved launches
still report only acceptance. Native-launch contract checks passed (44 tests),
and the complete real companion flow subsequently passed all 12 checks.

Release `26f846bf3` subsequently passed all 12 checks with packaged and installed
workers. These use a source Qt driver; separate actual frozen GUI smoke checks
verify opening/folding and clean exit. The installer is 126,133,598 bytes; all
3,110 installed payload CRCs, 27 native-library hashes and 28 notices passed.
The upgrade preserved 60 personal files hash-for-hash. Final keyboard/motion and
lifecycle checks passed 23 tests, after 883 broad regression passes and six
Windows symlink skips. See [release evidence](evaluations/notch-dock-2026-12-03.json)
for exact samples and limits, including unresolved cold local inference latency.

## Native UI polish correction (2026-12-04)

The user rejected the Dec3 motion, type, contrast and corner finish. Its passing
functional checks are not design acceptance. Reuse the same Python/Qt shell,
chat/permission contracts and local data; no new framework, font download or model.

The message overlay now takes its final geometry once before opening. Only the
notch contour and opacity animate, so paragraphs and scrollbars do not reflow.
The 240 ms open and 200 ms fold use continuous easing and a bounded 32 px message
slide. Controls fade after the notch opens and before it narrows. Effects are
disabled at rest. Animation endpoint configuration blocks signals: Qt otherwise
emitted phantom endpoint frames before starting/reversing a transition. Windows acrylic is paused during resizing to avoid rectangular
compositor trails, then restored at stable geometry; translucent paint remains.
One circular-arc path supplies the notch paint and native region, with a fringe
that preserves antialiased border pixels. Bubble hit regions follow the same
Qt stylesheet arc radii rather than mismatched quadratic approximations.

Native Segoe UI Variable Text falls back to Segoe UI; chat uses 14 px type and
20 px lines. Darker translucent surfaces and near-black text on orange improve
contrast on bright desktops. The verification harness measures actual compositor
surface colors, clear gaps and acrylic on light/dark synthetic desktops, and
samples a transition pair separately from screenshot capture. This is one-machine
evidence, not universal frame pacing, accessibility certification or exact Goldfish
timing. Qt's [rich-text documentation](https://doc.qt.io/qt-6/richtext-html-subset.html)
documents the supported paragraph line-height property used here.

## CPU surface and interaction correction (2026-12-04, supersedes acrylic)

The latest screenshot exposed a gap in the previous acceptance checks: empty
space between messages was clear, but native acrylic still painted outside the
rounded composer contour. The user also rejected the owl, inconsistent glass,
ordinary arithmetic task cards and foreground completion notifications.

Remove the unsupported acrylic compatibility API and its pause/restore timers.
Use Qt Widgets' CPU raster painter for per-pixel translucent gradients and shared
contours across composer, messages, panels and menus. This explicitly trades
background blur for correct corners and bounded native work. It does not capture
or retain the desktop, introduce Qt Quick/WebGL, or promise zero Windows compositor
GPU usage. Whole-window hit regions remain limited to visible chat surfaces.
Extended synthetic compositor checks compare actual outside-corner pixels with
the uncovered background, as well as message contrast and transparent gaps.

The original redesigned vector owl has finite blink/tilt gestures. Only the dock
owl schedules an occasional 45-second gesture; task-card owls have no idle timer.
Hidden/reduced-motion owners stop gestures. PyTweening 1.2.0 supplies a tiny
precomputed curve table; Qt drives finite interpolation. A native custom easing
callback caused an access violation during testing and was replaced, not shipped.
Buttons, new messages, menus, panels and settings-page arrivals use bounded
animations; existing text is not rescaled/reflowed per frame. Reduced-motion and
reduced-transparency accessibility remain available. License and adoption review
are in SOURCE_AND_DATASET_REGISTRY.md.

Settings is now divided into Appearance, Intelligence and Privacy, with working
hover and idle-motion controls. Calculator/time/date results use conversational
presentation while retaining deterministic workers, source evidence and history.
Application/file/web actions retain task controls. Completion notifications check
chat visibility rather than the active-window flag of the separate input window;
ordinary replies do not notify. Both local chat resource profiles and vision
requests explicitly disable GPU offload; Quiet limits threads to two, Balanced
chat to four. This is a request budget, not an OS-level resource sandbox.

The Goldfish public-documentation capability map is in IMPLEMENTATION_ROADMAP.md.
Reminder scheduling, inline rewriting, live dictation, passive memory and other
unimplemented functions have no decorative control pretending they work.
Passing source/package checks does not establish user design acceptance.

Dec5 release validation for runtime `6c27241a7` passed package/installed file and
license audits, actual frozen GUI/setup startup and all 12 companion flows using
the installed worker with the source Qt driver. The upgrade preserved 76 personal
files; the replacement installer is 126,145,236 bytes. Source regression passed
889 tests with six Windows symlink skips; final focused checks passed 72. The
installed cold-chat sample remained 29.47 s, so responsiveness is still an open
companion issue. Native OS-input automation could not connect to its helper;
synthetic Qt input/compositor checks are identified as such in the
[release evidence](evaluations/companion-ui-2026-12-04.json). No capability parity,
user acceptance, trained-model quality or zero-GPU claim follows from this gate.

## Companion latency audit (2026-12-05)

The user resumed the main companion work after the UI release. Profile the
existing path before adopting another model/framework: first local discovery and
server startup, then downloaded-model verification, native-template inference
and bounded streaming. A server-off sample needed 6.31 s for readiness. Its
model request spent 3.64 s loading, 6.48 s on 323 prompt tokens and 2.05 s generating.
The next warm request streamed after 0.63 s, demonstrating the importance of cache
state rather than establishing a general responsiveness guarantee.

Retain the native architecture, loopback-only checks and no-cloud fallback.
Reduce redundant system instructions and use a short TCP connection deadline for
local availability checks while preserving the read budget. Keep the model's
4096-token context, 600-token answer cap, CPU thread limits and finite residency;
do not conceal latency by introducing always-on inference or new model downloads.
Extend the shared ProviderResult with optional numeric timing metadata; the desktop
allowlists bounded integer engine durations before persisting seconds. Existing
providers retain an empty default. Chat text remains separate from diagnostics.

[Official chat API](https://docs.ollama.com/api/chat) documents the nanosecond
duration fields; the [local FAQ](https://docs.ollama.com/faq) documents explicit
model unloading used by the benchmark. Unloading a model does not clear OS file
caches. `scripts/benchmark_companion_chat.py` stores synthetic answers for manual
review as well as timing/code hashes. A revised-prompt quote-summary sample added
unsupported phishing context, so no complete language-quality pass is claimed.
Runtime action permissions are deterministic and independent of that wording.
