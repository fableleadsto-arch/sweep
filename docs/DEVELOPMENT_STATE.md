# Sweep continuation state

Updated: 2026-12-05. Read this file when the user says **continue**. Keep one
current backlog here; update evidence and the next action after each milestone.
The full original requirement mapping remains in `PRODUCT_REQUIREMENTS.md`.

## Product contract

Python-based installed desktop companion, one native top-screen chat dock with
history and settings. Users describe tasks or converse in the same chat. Local
AI inference remains the default; public web retrieval is a separate, requested
tool. The Oct28 directive permits future opt-in cloud processing with permissions
and cost limits; no cloud upload, charge or backend activation is authorized by
that architectural option alone.
Hide model/vendor details from routine interaction, retain honest diagnostics.
Preserve personal data and unrelated development work. Test focused changes,
commit and push them, then validate and replace the installer. Do not equate a
registered tool, UI control, or passing mock test with an operational feature.

## Latest direction and order

Dec5 the user asked to continue the main task after the installed UI pass. Resume
the companion-quality backlog with measured cold-chat latency and conversation
behavior, then source tracing/Tor and the ordered enterprise foundations. This
does not establish acceptance of the design or complete Goldfish parity. Both
standing directives were reread in full before this increment.

Dec4 latest correction: the user again rejected the visual result and explicitly
requested a redesigned animated owl, no rectangular corner spill, consistent
glass, symmetry, third-party motion code, CPU-only execution, ordinary arithmetic
as chat, and no task notifications while chat is visible. This is the active UI
gate, before capability expansion. Goldfish feature adoption is tracked in the
roadmap below the current UI work; no all-features/parity claim is justified.

Dec4 correction: the user rejected the Dec3 motion, typography, contrast and
corner finish. The functional release gate did not establish acceptable design.
Keep polishing this native UI against the supplied Goldfish screenshots before
other work. The current pass stabilizes text layout during motion, sequences the
controls and notch, strengthens contrast and aligns painted and native corners.
Source/package/installed validation for this follow-up is tracked below.

Dec3 user screenshots clarify the current UI gate: a 44×30 owl-only notch,
small hover controls, a slim input bar at the top, and separate floating messages.
Assistant bubbles are translucent with a light outline; user bubbles are orange.
Collapse pulls messages upward into the notch. The Dec2 enclosing panel is
superseded; its `01acf09b0` installer was built but deliberately not installed.
Finish this UI and verify it before returning to any other backlog.

Dec2 user priority: make the native dock's appearance and motion closely follow
the Goldfish companion, with glossy glass surfaces, polished transitions and a
usable chat-first layout. The first dark candidate was rejected; the corrected
source now has measured native blur and visible background translucency. The Dec3
floating-notch package and installed checks passed; exact Goldfish parity is not claimed. Reuse the native
Qt shell and preserve the Nov28 chat, permissions and resource improvements. This
UI milestone now precedes the pending Tor/source-tracing and enterprise work.

Nov26 user priority: companion quality first. Stop interpreting casual chat as
commands, improve the native UI, embed useful compact parts of the existing
mesh, and reduce CPU/GPU use without a 40+ GB download. This precedes the enterprise
foundation sequence. Preserve the workspace draft and unrelated model/training
work. Acceptance includes real native slang/chat/context, bounded mesh reasoning,
app launch, a file task, screen OCR and saved-screen follow-up, then packaged and
installed verification. Ordinary web browsing and original-source tracing were
both requested; explicit Tor access and source tracing remain pending after this
core companion milestone. Do not imply Tor routing is available yet.

Before **every new Sweep task**, read both full versioned directives:
[enterprise master](directives/SWEEP_ENTERPRISE_MASTER.md) and
[implementation resources](directives/SWEEP_IMPLEMENTATION_RESOURCES.md), then
this file. They were adopted Oct28 and copied byte-for-byte from the attachments;
`directives/manifest.json` preserves their hashes. [Adoption rules](directives/README.md)
explain precedence and local/cloud permissions.

The current commercial order is **audit -> shared foundations -> TradeOps -> pilot
-> commercial readiness -> optional Vision/TestLab/Evidence**, preserving the
general-purpose Python desktop companion. This supersedes the old Industrial /
Construction expansion order. The [implementation roadmap](IMPLEMENTATION_ROADMAP.md)
tracks phase gates and all nine required deliverables; the
[architecture audit](ENTERPRISE_ARCHITECTURE_AUDIT.md) contains the feature matrix.

Phase 0 remains active; the bounded document-foundation design is now recorded. A structural pass parsed 729 first-party Python
files with zero syntax errors; runtime boundaries and existing source/release
evidence were reviewed. All 43 resource candidates are tracked; four official
repositories were checked initially, without adopting dependencies or downloading
datasets. Rights, maintenance, compatibility and performance reviews remain open.
See [the registry](SOURCE_AND_DATASET_REGISTRY.md).

Adoption validation: both repository directive copies match the supplied attachment
bytes and SHA-256 hashes; 28 local documentation links resolve; registry IDs cover
all 43 candidates exactly once. Git attributes preserve the supplied line endings
so the manifest remains valid after checkout. The AGENTS.md change is limited to
the mandatory-read instruction; the user's separate dataset catalog remains untouched.

Companion compatibility priorities remain: cold reply latency, dependable device
actions, same-chat continuity, native UI usability, bounded memory, real public
research coverage and explicit failure recovery. Their verified improvements and
limits are below. Registries do not establish 120 working tools or general intelligence.

Optional shared compute must preserve standalone use and keep secondary devices
lightweight. Existing authenticated text hosting remains source-only with native
pairing, multi-device TLS, expiry/crash recovery and broader tenant isolation still
missing. Never send confidential business files to untrusted peers. Do not expand
hosting ahead of the first coherent TradeOps workflow.

## Notch polish follow-up (2026-12-04)

Historical checkpoint, subsequently rejected by the user. Runtime `b31c7499f`
was committed/pushed, packaged and installed. Package/installed checks verified
3,110 payload files, 27 native libraries and 28 media notices. Upgrade preserved
68 personal files. Actual frozen GUI/setup startup passed; all 12 companion flows
passed with the installed worker through the source native test driver. Cold chat
took 35.78 s (33.59 s to preview), app launch 2.10 s and screen OCR 1.63 s.
This evidence records function and preservation, not design acceptance.

- Fixed a motion defect: QVariantAnimation emitted endpoint changes while its
  stopped animation was being configured. Block those signals before starting
  or reversing, retaining the actual visible progress. The overlay now keeps its
  final width throughout opening/folding; long replies do not rewrap in motion.
- Sequenced 240 ms opening / 200 ms collapse, continuous control fade and a
  bounded 32 px upward message slide. Acrylic pauses during resize to avoid
  rectangular compositor trails, then restores after the final frame. No effects,
  worker polling or mask timer remain active at idle.
- Native Segoe UI Variable Text with Segoe UI fallback, 14 px chat text and 20 px
  line spacing. Increased dark glass tint and darkened orange-bubble text. Shared
  circular-arc contours and an antialias fringe replace mismatched corner masks.
- Actual compositor checks passed on synthetic white, dark (125% scale) and
  colored desktops. Assistant text contrast 11.08–14.77:1; user text 7.18:1.
  Clear gaps match the uncovered desktop exactly. Acrylic stripe contrast falls
  from about 48.2 to 0.3. The post-fix open/fold samples had maximum frame gaps
  of 18.94–25.42 ms; this is not a universal smoothness/frame-rate guarantee.
  Five-second idle UI CPU samples: 0–0.078% of total-machine CPU, excluding DWM/GPU.
- [Polish evidence](evaluations/notch-polish-2026-12-04.json) records the samples.
  Broad desktop regression: **885 passed, six Windows symlink skips**, 93.31 s.
  A final palette fix explicitly applies the input placeholder color across the
  owned tool-window boundary; its focused follow-up passed **51 tests**, 32.94 s.
  Ruff and scoped whitespace checks passed. Packaged/installed validation passed
  as recorded above. Cold inference and
  broader capability backlog are unchanged; this does not claim user acceptance.

## Floating notch release milestone (2026-12-03)

- Replaced the enclosing panel with a 44×30 owl notch, 136×30 hover strip and
  380×48 default input bar above floating bubbles. The grid menu contains history,
  settings and pinning; + contains attachments, screen reading and new chat.
  Original amber/cream vector owl, light outlines, orange user bubbles and
  finite upward fold motion follow the supplied screenshots. No copied branding.
- Windows acrylic originally blurred even the masked-out message gaps. Split the
  small composer into an owned tool window; only it receives acrylic. The clear
  message overlay's region includes bubbles/actions/scrollbar, leaving desktop
  gaps outside the native hit region. Both windows hide for approved screen OCR.
  Reduce motion/transparency and OS high contrast remain supported. Idle worker
  polling, effects and mask updates stop. No dependencies or models were added.
- Focused gate: **103 passed**; after final bubble/motion refinements, **49 passed**.
  Broad desktop/dock/chat regression: **883 passed, six Windows symlink skips**,
  224.23 s. Application checks: **44 passed**. Ruff and owned-file whitespace checks
  passed. Native source/package lifecycle checks include opening and folding the
  actual notch, not just constructing the window.
- Source real-worker flow passed all 12 checks: chat/slang, explanation, formal
  mesh reasoning, project recall, calculator, visible Character Map, CSV cleanup
  and JSON conversion with original preservation, screen OCR and saved-screen
  follow-up. Cold chat 23.74 s / first text 20.79 s; screen OCR 5.19 s. This UI
  work does not resolve cold inference latency.
- First app-launch check failed its visibility assertion: Windows accepted the
  request but the window was not observed inside 1.5 s. A bounded probe observed
  the window after 1.669 s. Increased the existing maximum observation grace to
  3 s without weakening success reporting; rerun verified the real window.
- Compositor, source and release evidence is recorded in
  [the notch evaluation](evaluations/notch-dock-2026-12-03.json). Native compositor
  screenshots use a wholly synthetic desktop; Computer Use's native pipe remains
  unavailable, so no independent OS mouse/keyboard inspection is claimed.
  Exact Goldfish timing/visual parity is not established.
- Built, committed/pushed and installed runtime `26f846bf3`. All 12 checks passed
  with both packaged and installed workers outside the repository. These flows
  use the source Qt test driver with the frozen worker; separate actual frozen
  GUI smoke checks exercise opening/folding, startup and clean exit. The final
  keyboard/motion/lifecycle regression passed 23 tests.
- Installed samples: substantive chat 24.15 s (first preview 22.05 s), project
  recall 4.75 s, observed app launch 4.26 s, screen OCR 3.72 s and saved-screen
  follow-up 18.12 s. Single synthetic runs under differing cache/load conditions,
  not a latency guarantee. Upgrade preserved 60 personal files hash-for-hash.

## Glass dock source milestone (2026-12-02)

Historical, superseded by the Dec3 floating-notch layout; never installed.

- Reused Python/Qt and existing actions. Native low-tint acrylic now lets the
  desktop show through; a reflective edge, compact composer, small suggestion
  chips and original vector controls replace the opaque toolbar/form treatment.
  The dock folds to 260×32; default open size is 560×460. Saved sizes are retained.
- Finite expand/fold transitions can reverse without losing the draft or saved
  size. Explicit folding suppresses accidental hover reopening. Settings and OS
  accessibility preferences disable motion/transparency. Worker polling stops
  between tasks. No desktop screenshot is used to paint the app, no new model,
  dependency, web host or continuous animation loop.
- Corrected source visual verification: actual Windows build 26200 compositor,
  synthetic background. Clear stripe contrast 127.65 -> blurred 0.80, with
  background color difference 86 retained. This rejects opaque material as a
  passing glass test. Five-second process idle samples: expanded 0.052%, collapsed
  0.026% of total machine CPU; compositor/GPU cost is not included. The first
  near-opaque candidate and default system backdrop were rejected, not successes.
- Focused checks: 100 passed; broader initial run 878 passed, six Windows symlink
  skips and two motion failures. Fixed deferred Qt fixture cleanup and hover
  reopening; ordered presentation/motion/appearance follow-up: 46 passed.
  Final broad regression: **880 passed, six Windows symlink skips**, 97.87 s.
  Ruff and scoped whitespace checks passed. Package gate remains pending.
- Real source native flow passed all 12 checks: slang and substantive chat,
  explanation request, compact mesh, context recall, calculator, visible Character
  Map launch, CSV -> JSON with original preserved, approved screen OCR and saved
  screen follow-up. Cold chat 29.14 s (first text 26.70 s); example first text 2.58 s;
  mesh 0.67 s, app launch 1.63 s, screen OCR 1.96 s. Styling does not solve cold
  model startup. Native compositor checks are separate from unavailable Computer
  Use OS input automation; no independent mouse/keyboard pass is claimed.
- See the architecture audit's native material decision and public reference/API
  sources. Windows acrylic uses an isolated compatibility API with a solid
  fallback; other Windows builds remain unverified. Permission/data boundaries,
  Tor/source tracing and enterprise backlog are unchanged.

## Current verified release

Installed code release: **`6c27241a7acd2077cb823a1d5e5afe2625a547e4`**, committed
and pushed. Installer: `dist/Sweep-Setup.exe`, **126,145,236 bytes**. The Dec5
upgrade preserved all **76 personal files hash-for-hash**. Dirty-tree provenance
is explicit; unrelated user work was not committed. The installer remains unsigned.
The new floating-notch UI replaces the Nov28 installed layout. Package and
installed verification passed app/setup checksums, all **3,112** payload CRCs,
**27** native-library hashes, **28** media notices and **two** motion notices. Isolated
frozen app/setup startup and clean-exit checks passed: package **8.18 / 3.80 s**,
installed **5.54 / 3.42 s**. No new models or inference frameworks were bundled.
The latency increment below is undergoing source/release validation.

## Companion latency increment (2026-12-05, source gates passed)

- Audited the local provider, worker and stream path. A server-off probe took
  6.31 s to start the engine; its first model request spent 3.64 s loading,
  6.48 s evaluating 323 prompt tokens and 2.05 s generating. These are separate
  samples from the previous 29.47 s installed flow; cache/load conditions differ.
- Condensed redundant companion instructions while retaining local identity,
  contextual/slang replies, uncertainty, untrusted-source handling and the absence
  of tool execution from chat. Actual action routing/permissions remain enforced
  outside the model. The same synthetic request now uses 159 prompt tokens.
- Three model-cold rounds per prompt, same installed model and CPU budget:
  baseline first text 12.47–13.21 s versus revised 8.15–8.40 s; baseline full reply
  14.32–14.66 s versus revised 9.39–10.53 s. Model unloading does not clear OS disk
  caches. Report raw small-sample results, not p95 or universal speedup claims.
- Local discovery keeps its two-second read budget but reduces TCP connection
  timeout to 0.5 s. Three closed-loopback-port samples took 1.07–1.26 s versus
  2.37–2.71 s with the old connection budget (including client creation).
  No idle warmup, extended model residency, new weights or framework was added.
- Local chat results retain bounded numeric timings for preparation, loading,
  prompt processing, generation and first visible text. No remote telemetry;
  internal timing details do not appear in ordinary chat. The reproducible
  `scripts/benchmark_companion_chat.py` uses synthetic prompts and preserves
  personal chats/settings; explicit model unloading is a benchmark option only.
- Six manual behavior samples: short slang/plan replies, supplied-name/project
  recall, honest screen limitation and ambiguity clarification. The untrusted
  quote did not cause an action claim, but its summary misinterpreted the quote
  and added unsupported phishing context. This is a recorded quality failure;
  general language/reasoning quality is not validated by latency improvements.
- Focused source checks passed 229 tests. Broader desktop/dock/provider checks:
  **889 passed, six Windows symlink skips**, 146.62 s. Ruff passed for owned desktop
  files; the shared provider file retains eight pre-existing UP045 annotation
  findings, excluded from its scoped lint check. Owned whitespace checks passed.
- All 12 real source companion flows passed. First substantive chat took 18.14 s
  (15.13 s to preview), app launch 2.24 s, screen OCR 3.46 s and saved-screen answer
  13.81 s. The new telemetry exposed 6.07 s model loading and 4.52 s prompt work in
  that cold reply; latency remains variable. See the [latency evidence](evaluations/companion-latency-2026-12-05.json).
  Package/installed checks follow; the verified UI release remains installed until
  the new package and data-preserving upgrade pass.

## CPU-painted companion revision (2026-12-05, installed gate passed)

- Removed native acrylic: it ignored masks and escaped the rounded corners.
  Shared alpha-painted contours now cover the notch, messages, menus and panels.
  These are translucent raster surfaces, not real background blur. No desktop
  screenshot is used to paint the app. Windows' own compositor GPU cost is not
  controlled or measured by Sweep.
- Redesigned the owl as an original small vector mark, with bounded blink/tilt
  gestures and a 45-second idle interval. Hidden/reduced-motion owners stop it.
  PyTweening 1.2.0 supplies sampled easing; Qt interpolates finite keyframes.
  An initial custom native callback crashed and was removed. No new render loop,
  model, web host or inference framework. See the resource registry for licensing.
- Message arrivals, controls, menus, settings tabs and panels have short motion.
  Reply widths remain stable while folding; outer gutters and vertical gaps are
  symmetric. Settings has Appearance, Intelligence and Privacy pages, with real
  hover/idle controls. History, attachment, permission and evidence actions remain.
- Calculator/time/date replies retain deterministic execution and saved evidence
  but display as conversation. Visible chat suppresses task-completion toasts;
  ordinary replies never produce them. Both chat profiles and image requests
  explicitly request CPU execution; thread limits remain bounded.
- Focused gate: 223 passed, 53.84 s. Broad gate: **889 passed, six Windows symlink
  skips**, 146.50 s. Final accessibility/panel/gesture checks: **72 passed**, 34.71 s.
  Ruff passes. Native synthetic
  light/wallpaper/dark (125% DPI) captures show zero RGB difference at sampled
  outside-corner/gap pixels. Reply contrast 10.89–16.10:1, user text 7.76:1.
  Largest sampled transition gaps 18.17–25.30 ms. Five-second idle process samples
  0–0.338% total-machine CPU; these exclude model work/DWM and do not cover a full
  45-second idle-gesture cycle. No universal smoothness/energy guarantee.
- All 12 real source companion checks passed, including the arithmetic-chat
  assertion, visible Character Map launch (2.59 s), file preservation and screen
  OCR (4.69 s). Cold chat took 44.52 s; this overlapped the end of regression work
  and is not a speedup benchmark. Saved-screen follow-up took 26.24 s. Cold local
  latency remains unresolved. [Evidence](evaluations/companion-ui-2026-12-04.json).
- Runtime `6c27241a7` is committed/pushed, packaged and installed. The replacement
  installer is 126,145,236 bytes. Package checks and all 3,112 installed-file
  CRC/size checks passed, with 27 native-library hashes, 28 media notices and both
  PyTweening notices verified. The upgrade preserved 76 personal files byte-for-byte.
  Actual frozen GUI/setup startup passed in isolated data directories outside
  the repository (packaged: 8.18/3.80 s; installed: 5.54/3.42 s).
- All 12 flows passed with the installed worker through the source native Qt
  driver, launched outside the repository. Arithmetic displayed as conversation;
  observed app launch took 1.88 s, CSV deduplication 1.04 s, JSON conversion 1.38 s
  with the original preserved, and screen OCR 1.77 s. First substantive local chat
  took 29.47 s (26.44 s to preview); saved-screen follow-up took 13.25 s. These are
  individual functional samples, not controlled performance comparisons. Installed
  file auditing briefly overlapped the beginning of this run.
- The initial build was interrupted and restarted. Both restarted PyInstaller
  stages completed and artifact checks passed; the redirected shell invocation
  nevertheless reported exit 1. Preserve that discrepancy in the evidence.
  Independent OS-input inspection remains unavailable: Computer Use reported a
  missing native pipe on Dec5. The Qt driver is not an independent mouse/keyboard
  test. User design acceptance and complete Goldfish capability parity remain open.

## Retained companion foundation (2026-11-28)

The following measurements belong to the previous `efd351b4c` release; they are
historical evidence, not new measurements of the Dec3 UI.

The Nov28 release is verified: ordinary chat uses
plain streaming and no per-thread local consent/task-result chrome. A desktop
intent guard separates prose/idioms from supported actions, preserves URL payloads
and keeps private file/note lookups local. Worker approval and execution now use
the same normalized command. Existing app/file/web/screen permissions remain.
The compact mesh adds strict formal-chain reasoning without frameworks or weights;
existing classifier checkpoints and unevaluated nano/small generators are not a
validated replacement for the installed chat model. The source closure is nine
files / 73,392 bytes. Quiet/Balanced chat budgets and in-place UI updates reduce
avoidable processing. No new package/model download was performed.

Source regression: 922 passed, six Windows symlink skips (92.88 s), followed by
additional routing/privacy/approval fixes: 250 passed, one skip (27.25 s). Ruff
and scoped whitespace checks pass. Real source native flows passed slang/chat,
project recall, mesh reasoning, calculation, observed Character Map launch,
CSV deduplication -> JSON, screen OCR and saved-screen follow-up. Source samples:
greeting 0.39 s, cold chat 28.24 s (first text 25.11 s), warm example 8.89 s
(first text 2.41 s), mesh 0.71 s, app launch 1.66 s and screen OCR 1.61 s.
Native screenshots at 720px and 380px were inspected. Mesh tests
include 18,396 deductions checked against independent truth-table/order oracles.
[Whole-engine resource samples](evaluations/companion-resources-2026-11-26.json):
two warm synthetic replies per profile; previous automatic 44.2–44.3% machine CPU,
Balanced 29.9–32.9%, Quiet 14.7–15.2%. Quiet completion took 3.38–4.17 s versus
2.18 s automatic and 2.20–2.70 s Balanced. Observed summed RSS stayed around
2.1 GiB; no meaningful RAM or GPU savings established. These are small cached
samples, not p95, energy or quality benchmarks. Computer Use still reports a
missing native pipe after retry/reset on Nov28; use native Qt checks and do not
claim independent OS-input automation.

Frozen workers outside the repository passed calculator, CSV, text, PDF, DOCX and
OCR checks with original fixtures unchanged. The packaged and installed native
flows also passed slang/chat, explanation requests, mesh reasoning, project recall,
calculation, observed Character Map launch, CSV cleanup -> JSON, screen OCR and
saved-screen follow-up. Installed samples: greeting **1.35 s**, substantive chat
**5.90 s** (first preview **2.05 s**, model already loaded), formal reasoning
**0.69 s**, app launch **1.61 s**, screen OCR **1.66 s** and saved-screen answer
**10.34 s**. Packaged substantive chat took **20.81 s** with first preview at
**16.74 s**. Cache/load conditions differ; these are single synthetic samples,
not a guarantee of cold-start responsiveness or general conversation quality.

App/setup checksums, all **3,110** installed payload CRCs, **27** native-library
hashes and **28** license-notice hashes passed. The bundled archive includes the
nine-module compact mesh closure without training/model frameworks or checkpoints.
An isolated Dec2 repeat of installed-app/setup `--smoke-test` passed clean startup
and exit (**8.75 / 6.50 s**); it did not write personal chat/settings. Release
observations are retained in [the verification record](evaluations/companion-release-2026-11-28.json).
The source-only idle Qt samples were **0.0% / 0.078%** total-machine CPU over five
seconds expanded/collapsed, with no model loaded and no pre-change comparison.
This is not a measured total-application memory or GPU improvement.

## Previous verified release (2026-11-25)

Installed code release: **`8ab3f4408`**, committed and pushed. Installer:
`dist/Sweep-Setup.exe`, **126,047,992 bytes**. Normal upgrade on Nov25 preserved
all **44 personal files hash-for-hash**. Dirty-tree build provenance is explicit;
unrelated work remains unstaged. Later verification/docs commits do not change
the packaged runtime. Installer remains unsigned.

This release adds explicit primary-screen OCR with per-capture approval,
dock hide/restore, no retained screenshot, same-chat source follow-ups, immediate
greeting/help replies and a shorter chat prompt. No new dependency, cloud route,
model download, continuous monitoring or arbitrary visual UI automation.

Desktop regression: **725 passed, 6 skipped** (731 collected; Windows link
privileges account for skips). Final screen/context checks: **72 passed, 1 skipped**.
Ruff passes for all changed Python files. Native source and packaged-worker
integration passed real local chat/context recall, calculation, observed Character
Map launch, CSV deduplication -> JSON, screen fixture OCR and a grounded follow-up.
The installed workers passed the same flows. Screen testing needed a corrected
borderless fixture: exclusive full-screen sometimes minimized when focus changed,
so those initial fixture assertions were failures, not product success evidence.
`scripts/verify_companion_desktop.py --exe <Sweep.exe>` reproduces these checks;
`--screen-only` reruns the capture/follow-up slice. Use an unlocked test desktop.

Installed samples: greeting **2.06 s**, substantive chat first preview **2.76 s**,
completion **9.76 s**, context recall **4.60 s**, calculation **0.99 s**, app launch
**1.31 s**, CSV deduplication **1.06 s**, JSON conversion **1.14 s**, screen OCR
**1.08 s**, saved-screen answer **7.26 s**. The packaged substantive request took
**19.33 s** with first preview at **15.83 s**. An earlier cold baseline took
**31.11 s**. These are single synthetic samples under different cache/load
conditions, not a controlled speedup benchmark or percentile guarantee.
Public web source checks returned a readable example.com page in **6.73 s** and
eight search sources in **4.13 s**. That does not certify all providers or websites.

Packaged and installed verification passed app/setup checksums, all 3,110 installed
payload CRCs, 27 native-library hashes and 28 license-notice hashes. Native installed
app and installer launch/clean-exit checks passed (**3.37 / 4.28 s**). Native Qt
integration screenshots were inspected at 720px and 380px widths. Independent
desktop-control inspection was unavailable: the Computer Use native pipe was
missing after the documented retry/reset sequence. Do not claim an independent
mouse/keyboard automation pass. Automatic approval review blocked deletion of one
failed test's temporary workspace; it was left in place, not retried through another tool.

Limits: OCR reads only visible primary-display text; recognition can be wrong and
follow-ups use a saved observation. Cold inference still needs work. Basic tools
are operational; general autonomous UI control, broad OSINT coverage, the shared
host's native client and the enterprise products are not completed by this release.

## Source prompts

- Original desktop prompt: local attachment
  `d57a0fcc-302b-4358-9d23-1b3149d06156/Pasted text.txt`.
- New multi-industry prompt, read 2026-10-14: local attachment
  `619db2be-9d61-471a-a329-3aec00989c0d/Pasted text.txt`.
- Latest explicit user corrections take precedence: a usable local companion,
  reduced resource use, reliable device actions and remembered continuation work.
- Both supplied prompts were reread on 2026-10-23. The latest direction is to
  improve the already-built infrastructure at that milestone. Prioritize reliable companion tasks,
  recovery and evidence, then the first TradeOps workflow. The optional text host
  is useful existing work, but does not satisfy those desktop requirements.
- Oct28 enterprise master and resource directives supersede the commercial
  sequence above; their full repository copies are linked at the top of this file.
  Both were read in full and preserved with attachment hashes. Phase 0 remains active.

## Repair evidence (2026-10-21)

- `6f8a70ce4`: conversation-scoped document/data follow-ups and this continuation
  file; `b1688cffb`: retain completed native cards during streaming.
- `48c4b74ee`: native local chat stream/resource bounds; `2436c7d4d`: installed-app
  discovery/launch receipts; `bf1d9a214`: mesh integrity and bounded retention.
- Source native dock + real local model compared synthetic invoice quantity 12
  against packing-list quantity 10 in 15.79 seconds. Queued deduplication then JSON
  conversion took 2.41 seconds and preserved the original CSV.
- Real Character Map launch: observed its owned window in 2.12 seconds; only the
  test-owned window was closed afterward.
- Oct18 chat measurements: cold greeting first text 14.14 s / total 16.63 s;
  warm companion first text 2.69 s / total 10.05 s; warm supplied-name/project
  recall 4.66 s / 6.86 s. A repeated cached-prefix trial was faster, but is not a
  general response-time guarantee. Model allocation was about 2.16 GB on CPU.
- Focused checks: 302 passed across providers/streaming/apps/controller/mesh;
  118 mesh checks passed after adding retention bounds; 58 context/follow-up checks
  passed with one Windows symlink-fixture skip. Earlier desktop integration set:
  242 passed, two symlink skips. Broad release regression: **933 passed, six
  skipped** (Windows symlink fixture privileges), 153.15 seconds.
- Known gap: source labels and reviewable excerpts are deterministic; model-written
  inline citations and factual interpretations still require checking. This is
  not the complete TradeOps reconciliation workflow.

## Shared desktop evidence milestone (2026-10-23)

- Reused the existing task store and context result checks in one lightweight
  `desktop.results` contract. Completion, native chat/history, result actions,
  exports and follow-up sources all use it. Reads reject redirected/nonregular,
  changed, oversized or damaged files; finite JSON, unique keys, bounded nesting
  and the fields used by native views are validated. Result bytes are capped at
  2 MB, nesting at 64 levels and structure at 100,000 values. These are application
  bounds, not OS isolation, tamper-proof evidence or total process-memory limits.
- Completion saves validated UTF-8 evidence atomically before updating status.
  Disk/validation failures fail the active task and allow the queue to continue.
  A crash between evidence and metadata writes remains interrupted on recovery.
  Earlier records/results are retained; retry creates a fresh task and approval.
- Damaged/missing results show a native recovery card and are excluded from chat
  context and export. Actions reject another conversation's task, including an
  inconsistent chat record. Existing seven completed personal results all passed
  the new reader without modification. The recovery card was visually inspected.
- A delayed transcript scroll callback now has its Qt owner as context, so closing
  the transcript cancels the callback instead of accessing a destroyed widget.
- Native source dock with real local workers/model: synthetic invoice quantity
  12 vs packing quantity 10 comparison completed in 36.28 s (31 preview events);
  queued deduplication-to-JSON finished in 1.95 s and preserved the source CSV.
  This run overlapped regression work and does not establish improved latency.
- Full desktop/dock regression: **645 passed, six skipped**, 94.30 s. Skips are
  Windows symlink-fixture privileges. Includes actual worker queue failure/retry,
  corrupted/missing/oversized result recovery, cross-chat action denial, interrupted
  persistence and transcript destruction. Ruff and owned-file whitespace checks
  passed. Native packaging and upgrade completed; see the current release above.
- Still missing: explicit dependency retry/resume, project workspaces, complete
  TradeOps extraction/reconciliation, broad operational OSINT coverage and mesh
  integration. Cold inference startup remains slow. Do not mark the main prompt
  complete based on this infrastructure repair.

## Native recovery and UI milestone (2026-10-24)

- The dock groups attachment, input and send controls into one composer; input
  grows for up to five explicit lines. Empty Send is disabled, Stop appears only
  for active work, and the conversation title/queue summary remain visible.
  The compact header and secondary-action menu keep narrow layouts usable.
- Failed/interrupted follow-ups offer **Review recovery**. The panel retains
  valid original sources and offers completed retry descendants from this chat,
  showing a saved excerpt. Replacements must be selected explicitly. **Retry
  source** creates one task through existing approval/worker paths; return to
  the panel after completion to retry the follow-up with new source IDs.
- Selection is revalidated after the modal review. Other chats, changed request
  scopes, running/queued results, damaged evidence and cyclic retry chains are
  excluded. Up to eight available choices per source are read, including a valid
  original and the most recent retries. Records/grants remain immutable; normal
  remembered permissions still apply. Cancelling review or denying an action
  creates no work. No automatic computer-action replay or implicit fallback.
- Source dock fresh-start check recovered a queued follow-up as interrupted,
  then retried a failed CSV cleanup and explicitly rebound JSON conversion:
  two approvals, two output rows, original CSV/old references preserved, 1.34 s.
  Welcome, 420-pixel dock, recovery review and recovered artifact were inspected.
- UI checks found and fixed stale deferred scroll restores. One Qt-owned timer
  now coalesces updates, preserving selections/reader position and cancelling
  safely on widget destruction. No idle animation/timer was added.
- Broad desktop/dock regression: **656 passed, six Windows symlink-fixture
  skips**, 78.68 s. Final recovery/chat checks: **46 passed**; final bounded-choice
  checks: **eight passed**. Ruff passed. Native packaging, installed upgrade and recovery checks
  completed Oct28; see the current release above.
- Limits: manual recovery one dependency at a time, bounded to retained chat
  records; no general DAG or project workspace. A missing original task record
  requires reattaching/recreating the request. Choosing a saved result cannot
  restore a deleted generated artifact. TradeOps and cold latency remain open.

## Source-linked document foundation (2026-10-28)

- Reread both full directives and reviewed existing reader/result boundaries.
  Added the initial TradeOps specification, threat model, evaluation protocol,
  market-validation hypotheses, cost baseline and deployment guide. All nine
  required documents now exist; they explicitly distinguish design from operation.
  Broader dependency/security review and representative customer data remain open.
- Added `sweep.documents`, a source-only additive API over the existing granted
  PDF/DOCX/text reader. Immutable versioned snapshots retain original hash/bytes,
  parser/version, actual PDF page text and extraction hash. Exact references bind
  document + extraction + unit + Unicode range + quote; altered evidence, invalid
  types, unknown fields and invented DOCX/text pagination are rejected.
- Partial/empty extraction stays explicit. Mixed PDFs expose pages without
  selectable text and require review. Hashes are not authenticity or permission;
  the eventual workspace caller must enforce membership before resolution.
  No business fields, correction ledger, tenant store or comparison UI is claimed.
- **186 tests passed, one Windows symlink-fixture skip**, 4.78 s, across the new
  contract and existing document/data/result paths. Includes real PDF/DOCX/text,
  changed source/quotes, Unicode, no-text/mixed/partial pages, permission denial,
  malformed/encrypted input, no model/network/GUI imports in isolated text ingestion,
  and maximum Unicode snapshots saved through the existing result contract.
  Ruff passed for all three new Python files.
- All nine required documents are present; 33 local links resolve. Directive
  hashes remain unchanged and recorded benchmark code hashes match measured files.
- Reproducible `scripts/benchmark_documents.py --runs 3` completed nine fresh
  process runs with fixed synthetic inputs and source preservation. Exact samples,
  parser/environment/code/fixture hashes and OS peak process memory are in
  [the baseline](evaluations/document-foundation-2026-10-28.json). See
  [cost scope and measurements](COST_AND_UNIT_ECONOMICS.md). Tiny files and three
  samples per format do not establish production accuracy, latency or p95.
- This increment is **source-only** and is not routed by the installed dock.
  Existing runtime files, personal data and installer remain unchanged at
  `3ae1258be`. No dependency/model download, new cloud connection, migrated history
  or new desktop control. Packaging follows native integration of a complete slice.

## Next action and release gate

Runtime `6c27241a7` is installed with 76 personal files preserved; its replacement
installer and installed flows are verified. The older Dec4 installer was replaced.
The user has requested continuation of the main task; finish the measured latency
increment and its release checks. Retain the user's five screenshots and any
subsequent feedback as the UI reference.
Exact reference parity and independent OS-input inspection remain unverified;
passing functional checks does not establish that the user accepts the design.
After the UI priority is satisfied, continue original-source tracing and explicit Tor access (both requested,
neither completed), and evaluate compact learned chat models against actual
conversation quality before adopting any checkpoints. Preserve regular public
browsing and native action permissions. Return to local workspace/version storage and correction
history through the existing task boundary, with backup/rollback and cross-workspace
tests before migrating any personal data. Use the new source snapshot contract;
then implement deterministic invoice/packing-list fields and reconciliation,
followed by native side-by-side review and report/export. Follow the ordered
increments and contracts in IMPLEMENTATION_ROADMAP.md and TRADEOPS_PRODUCT_SPEC.md.
Finish relevant dependency/security/resource reviews as each adapter is selected;
no representative customer pilot data or proven commercial demand is available.

Keep the companion operational and test native progress, long/narrow layouts,
source navigation, permissions, failure recovery and original-file preservation.
Document-only continuation updates do not need a new installer. Runtime changes
must pass packaged and installed checks before replacement.

Hosting backlog remains: native pairing/host settings and a lightweight client
with explicit certificate trust and OS-protected credentials. Route only text
after consent; keep desktop actions and local file grants on the client. Local
standalone remains the default; a paired second device must not need a model.
Use `companion.hosting`, not the legacy global token/`RemoteWorker` example.

For that host, validate real multi-device TLS/load behavior, timed result retention and
crash recovery. Broader remote files/tasks need tenant workspaces and OS isolation
before exposure. Cold local reply latency is still a priority: the latest real
host run took 32.55 seconds for its first reply; shared queuing does not fix cold
model loading. Do not describe the companion as responsive in all conditions.

The legacy capability regression also exposed unavailable symbolic math, charts,
graphs, vision and NLP dependencies in the development environment; include them
in the operational-tool audit, not the count of working OSINT features.

Complete targeted code fixes and meaningful tests; record actual latency/app
launch measurements; run relevant regression checks; commit only owned changes;
push; rebuild the native installer; exercise the packaged paths outside the repo;
upgrade and verify preservation. Record remaining failures rather than claiming
the complete master prompt is implemented.

## Shared compute foundation evidence (2026-10-22)

- New host pool defaults: one running process, 32 outstanding jobs globally,
  eight per owner, 64 KiB JSON job specifications, 64 completed statuses in memory,
  and a five-minute timeout. Queue limits include running work. Dispatch is fair
  by job, not by equal CPU time; it does not balance multiple machines.
- Status and cancellation are owner-scoped; IDs are host-generated. The trusted
  caller must supply authenticated identity. This is not authentication or an OS
  sandbox; worker processes still run under the host account.
- Cancellation waits for actual process exit before slot reuse. Crashes without
  valid results fail honestly; unsafe IDs, duplicate overwrites and invented
  cancellation records are rejected. Child status writes use atomic replacement
  and bounded Windows file-lock retries. Task kinds no longer silently fall back.
- Removed eager NumPy import; CPU version/probes and pool import require no
  numerical/model frameworks. CPU availability/support now reflect dependencies
  and operations it actually implements. Idle pool threads exit automatically.
- **83 passed** across pool, existing compute and API checks (19.81 seconds),
  including two real owner-scoped CPU jobs, actual process crash/cancel tests,
  concurrent admission and an isolated import check. One upstream test-client
  deprecation warning remains. Ruff and owned-file whitespace checks passed.
- Wider legacy capability run: 94 passed, five failed and three skipped. The five
  failures are missing optional dependencies (`sympy`, `matplotlib`, `networkx`,
  `cv2`, `spacy`/`nltk`), independently confirmed absent. This is not an all-suite
  pass. No optional packages were added to the lightweight desktop build.
- Pool state is in memory; persisted worker files have no retention/restart
  recovery policy yet. This source-only host milestone does not replace installed
  desktop code release `4d42bba69` or claim a working network-hosting product.

## Authenticated text host evidence (2026-10-22)

- Source milestone only: `companion.hosting` CLI creates organizations/users and
  ten-minute single-use invitations locally. Device credentials expire after
  30 days; only high-entropy secret digests are stored in SQLite. Every API call
  rechecks credentials; multiple devices share their user's queue quota.
- Separate native-client API supports pairing, own identity/revocation, text jobs,
  bounded status previews/results and cancellation. No legacy execution routes,
  model selection, client-provided identity, file access or computer-action routes.
- Loopback-only HTTP; non-loopback CLI binding requires TLS and explicit host
  names. Forwarded headers are not trusted. Browser-origin requests, query tokens,
  oversized bodies and extra execution fields are rejected; validation errors
  do not echo credentials. No network service was left running during this work.
- Text inference reuses downloaded-model validation and local streaming in real
  child processes. Normal terminal/shutdown paths delete host-owned temporary
  prompt/status files; personal configuration and history remain untouched.
- **154 tests passed** (37.20 s): identity/API/worker/CLI, existing pool/compute/API.
  Includes concurrent invite redemption, expiry, revocation, user boundaries,
  quotas, transport/body limits, controlled-engine subprocesses, cancellation and
  cloud-alias rejection. One upstream test-client deprecation warning remains.
  Ruff checks passed. Earlier optional capability dependency gaps remain open.
- Actual local TCP host + installed model, two synthetic users: first preview
  31.59 s, first completion 32.55 s; second completion 35.31 s including waiting.
  Second job was observed queued. Foreign read/cancel denied, revoked credential
  rejected, all job files/processes cleaned and personal settings hash preserved.
- Remaining: native client pairing/trust/protected token storage; multi-machine
  TLS/load tests; idle result expiry and crash residue cleanup/recovery. Revocation
  blocks new API requests but does not cancel already admitted work. Host operator
  can access host-side data; owner checks are not OS isolation. Installer still
  identifies desktop code `4d42bba69`; no desktop behavior changed this milestone.
