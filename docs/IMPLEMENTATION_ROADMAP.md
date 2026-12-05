# Sweep implementation roadmap

Adopted 2026-10-28. Read both [standing directives](directives/README.md) in full
before every new task, then [DEVELOPMENT_STATE.md](DEVELOPMENT_STATE.md). This is
the current execution order; the original companion backlog remains supported.
Statuses use the master directive's vocabulary. Targets are not achievements.

**Dec5 main-task continuation:** after the installed UI pass, the user requested
the main task again. The next companion increment shortens redundant cold-chat
instructions, bounds stopped-engine discovery and records local timing phases.
It preserves CPU budgets, model residency, action permissions and the native UI.
Compare actual model-cold requests and review synthetic behavior before release;
language-quality failures remain explicit. Source tracing/Tor and the shared
document/workspace -> TradeOps order remain subsequent work. UI acceptance and
complete Goldfish parity are not inferred from this direction change.

**Latest Dec4 UI gate:** the user rejected `b31c7499f` despite its successful
installed checks. Replace acrylic corner spill, redesign the owl, use a small
motion library, carry a consistent material across every surface, and keep
ordinary math in chat with no foreground completion notifications. Use CPU
rendering/inference. Source revision now uses PyTweening + Qt raster painting;
release validation passed on Dec5 for `6c27241a7` (see DEVELOPMENT_STATE.md). Do not mark this
design accepted from a passing test suite.

### Goldfish feature adoption, verified against public docs on Dec4

The screenshots are the visual reference; documentation does not establish exact
animation timings. The following is a capability map and continuation order,
not a claim that Sweep implements everything Goldfish advertises.

| Reference interaction | Sweep status and next working increment |
|---|---|
| Small chat bar, hover controls, pin, resize, desktop pet | Top notch, pin and two sizes implemented; bounded owl motion/hover preferences packaged and installed in `6c27241a7`. Free pet/other screen edges remain planned. |
| Conversation, reminders, recurring prompts, briefs, nudges/inbox | Local chat/history implemented. Persisted local scheduler, delivery inbox, snooze/cancel and restart recovery are planned; no reminder button until execution works. |
| Settings appearance, text scaling, auto-hide/dim, identity | Native appearance/intelligence/privacy pages and hover/idle controls packaged and installed in `6c27241a7`. Text scaling, edge positions, identity editing and auto-hide/dim are planned. |
| Memory with entities and local activity capture | Current chat/context only. Opt-in capture, pause/exclusions, searchable entity views and retention/deletion need design and implementation; no passive capture enabled. |
| One-key writing in another application and edit mode | Planned after UI: explicit selected-text capture, local preview, approved replace, undo and Escape; never overwrite an unrelated field. |
| Dictation with hold/release and hands-free mode | Existing granted audio-file transcription; live microphone permission, key gestures, cancellation and insertion remain planned. |
| Configurable shortcuts, tutorials, diagnostics and release notes | Fixed global reveal/Escape and diagnostics exist. Shortcut recording, interactive onboarding and in-app release notes remain planned. |
| MCP memory connections | No audited desktop memory MCP product; explicit client pairing and local scoped read access remain planned. |
| Account/community/billing controls | Reference-only product features. Do not add decorative accounts, payment or community buttons to the local companion. |

Sources: [chat](https://docs.goldfish.sh/guides/chat/),
[settings](https://docs.goldfish.sh/reference/settings/),
[writing key](https://docs.goldfish.sh/guides/the-goldfish-key/),
[edit mode](https://docs.goldfish.sh/guides/edit-mode/),
[dictation](https://docs.goldfish.sh/guides/voice-dictation/),
[privacy](https://docs.goldfish.sh/privacy/).
These future additions must preserve Sweep's local-only contract and existing
permission boundaries. Finish the UI gate before expanding this list in code;
the enterprise order below remains the commercial roadmap.

**2026-12-05 release checkpoint:** the CPU-painted revision passed source checks
(889 tests, six symlink skips; final focused 72), frozen GUI/setup startup, all
3,112 installed payload checks and 12 installed-worker companion flows. Upgrade
preserved 76 personal files. [Evidence](evaluations/companion-ui-2026-12-04.json)
records exact scope and limitations. First substantive chat still took 29.47 s;
this release does not resolve cold inference or establish design acceptance.

**2026-12-04 visual correction:** the Dec3 release did not meet the user's design
expectations. Prioritize smoother motion without text reflow, clearer typography,
contrast over bright/dark desktops, and consistent antialiased corners. Preserve
the tiny notch/floating chat structure and existing functional routes. Repeat
visual, interaction and release checks for the polish pass; broader work stays
behind this UI priority.

**2026-12-03 supplied visual references:** replace the enclosing panel with a
tiny owl notch, 136×30 hover strip, 380×48 input bar and floating chat bubbles.
The input stays above the messages; folding moves them upward. Preserve chat,
tasks, settings/history and accessibility. An owned native notch window confines
Windows acrylic to the input surface; the transparent message window has a
surface-only hit region. The Dec2 installer was withheld. The new source, package
and installed checks passed; keep UI refinement ahead of the remaining backlog.

**2026-12-03 floating-notch checkpoint:** runtime `26f846bf3` is committed, pushed,
built and installed. All 12 real companion flows passed at source/package/installed
stages; actual frozen GUI open/fold/startup checks and full payload verification
passed. The 126,133,598-byte installer preserved 60 personal files. Broad desktop
regression passed 883 tests with six Windows symlink skips; the final keyboard,
motion and lifecycle checks passed 23 tests. [Release evidence](evaluations/notch-dock-2026-12-03.json)
records the compositor checks and timings. Exact Goldfish parity, independent
OS-input inspection and user design acceptance remain unverified; cold inference
latency is unresolved. This checkpoint does not complete the enterprise roadmap.

**2026-12-02 explicit priority change:** inspect Goldfish's actual companion dock
and use its glass treatment, layout and motion as the native UI reference. This
priority remains ahead of Tor/source tracing and enterprise increments. Retain
working chat/history/settings, keyboard access, screen/action permissions and
light idle resource use. Verify real narrow/long layouts, animation cancellation
and reduced-motion behavior; repeat package/installed checks before releasing.
Do not claim exact visual parity or a finished redesign before those checks.

**2026-11-26 explicit priority change:** the user reports poor everyday chat/UI
and requests companion quality, compact reuse of the neural mesh, and lower
resource use first. Fix conversational intent versus actions, native chat flow,
bounded inference and embed only validated lightweight reasoning; verify source,
packaged and installed behavior before resuming enterprise increments. Regular
web browsing already exists; original-source tracing and explicit Tor access
remain requested follow-ups, with no current Tor implementation claim. Enterprise
requirements remain open. The workspace draft stays parked without migration.

**2026-11-28 companion checkpoint:** committed/pushed runtime `efd351b4c` is built
and installed. Source/package/installed flows passed slang/chat/context, compact
formal reasoning, app launch, CSV transformations and screen OCR/follow-up. The
126,100,630-byte installer preserved 60 personal files during upgrade. The full
payload, native libraries and notices verified; isolated native app/setup startup
was rechecked Dec2. See [release evidence](evaluations/companion-release-2026-11-28.json)
for measured samples and limits. Cold inference and broad companion-quality
evaluation remain open; embedded deterministic reasoning is not a trained LLM.

## Phase gates

| Phase | Status | Work and acceptance evidence |
| --- | --- | --- |
| 0: Audit and validation | Partially implemented | Structural inventory and initial architecture audit recorded; registry started. Initial TradeOps spec, threat model, evaluation protocol and synthetic cost baseline recorded; dependency/security and representative-data assessment remain. Customer access is currently unavailable. |
| 1: Shared foundations | Partially implemented | Existing native tasks/results/approvals/local adapters reused. Source-only versioned document snapshots/references now tested; workspace ownership, correction/audit storage and native integration remain. |
| 2: TradeOps MVP | Planned | Invoice + packing-list workflow; deterministic discrepancies, native side-by-side source review, corrections, CSV/Excel report, draft communication and separately approved follow-up. |
| 3: Pilot readiness | Planned | Representative authorized corpus, measured exact-match/alert precision and sample sizes, resource/cost metrics, security tests, onboarding, deployment/recovery. |
| 4: Commercial readiness | Planned | Metering/billing experiments, team roles, monitoring/support, signed reliable updates and measured capacity. No hardcoded pricing before validation. |
| 5: Optional modules | Planned | Independently enableable Vision, TestLab and Evidence; validated separately. Small synthetic fixtures support internal QA earlier. |

## Next increments in order

1. **Finish the bounded Phase 0 design.** Specify an initial workflow: one commercial
   invoice and one packing list for the same shipment, local text-bearing PDFs
   first. Record unsupported scanned/layout cases explicitly; OCR/table support
   follows measured parser selection. Define field/source schemas, matching rules,
   security boundaries and a synthetic gold fixture suite. Do not fabricate fields
   or pretend arbitrary layouts are supported by template-specific extraction.
2. **Implement source-linked ingestion.** Preserve original SHA-256, page text and
   bounded source locations using `desktop.data_tools`; distinguish unavailable
   regions from exact coordinates. Schema versions, missing/ambiguous states,
   parser/version metadata and deterministic tests. No extra model download needed
   for text extraction. Add migration compatibility checks for existing results.
3. **Implement workspace and review state.** Explicit local workspace IDs/membership,
   document versions, corrections retaining original values, append-only application
   audit events and export/delete behavior. Backup/rollback and cross-workspace tests
   precede data migration. Do not describe application logs as tamper-proof.
4. **Implement TradeOps rules and chat route.** Validate quantities/units, identifiers,
   currencies, totals, dates, duplicates and required fields. Use decimal arithmetic;
   avoid fuzzy matching silently assigning unrelated lines. A discrepancy links to
   both source fields and states its rule and uncertainty. No LLM is needed for
   arithmetic. Approvals, cancellation and retry reuse current task infrastructure.
5. **Make the native review workflow usable.** Side-by-side documents, discrepancy
   list, clickable page/region evidence, correction history and reviewable report.
   Verify narrow dock/expanded workspace, keyboard navigation, long files, failures
   and interrupted jobs. Controls ship only with actual behavior.
6. **Complete report and follow-up.** CSV and Excel exports with formula-injection
   protection, original files preserved; draft email is a saved artifact. Sending,
   portal submissions and modifying a business record require separate approval of
   the exact action, destination and data. No live connector is assumed available.
7. **Measure and prepare pilot.** Use permitted representative data and reproducible
   extraction/reconciliation scoring. Record cold/warm timings, total process RAM,
   per-document cost and reviewer correction time. Proposed 95% critical-field
   exact match and 98% severe-alert precision require actual denominators and
   uncertainty intervals. Stop release on any known cross-tenant exposure.

### Oct28 foundation checkpoint

The design and source-only ingestion/reference increment are implemented and
covered by 186 passing focused tests (one platform skip). Desktop routing, local
workspaces, correction persistence and business-field extraction are not yet
implemented. Next is increment 3; retain the schema and reference invariants when
wiring workers and UI. No installer update is needed for this unconnected library.

## Required deliverables and current state

| Deliverable | Status | Completion criterion |
| --- | --- | --- |
| [ENTERPRISE_ARCHITECTURE_AUDIT.md](ENTERPRISE_ARCHITECTURE_AUDIT.md) | Partially implemented | Initial inventory/map/risks measured; deeper dependency/security and footprint assessment remains. |
| [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) | Partially implemented | Governing sequence and acceptance gates recorded; refine estimates and implementation scope as Phase 0 closes. |
| [SOURCE_AND_DATASET_REGISTRY.md](SOURCE_AND_DATASET_REGISTRY.md) | Partially implemented | All 43 candidates tracked; verify relevant resources before use, then complete remaining reviews by module. |
| [TRADEOPS_PRODUCT_SPEC.md](TRADEOPS_PRODUCT_SPEC.md) | Partially implemented | Initial local workflow, source/field contracts, matching, correction and UI acceptance examples recorded; MVP still planned. |
| [SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md) | Partially implemented | Initial assets/boundaries/control gaps/tests recorded; hosted and workspace controls not implemented. |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | Partially implemented | Foundation invariants and scoring defined/tested; representative extraction/reconciliation evaluation pending. |
| [MARKET_VALIDATION.md](MARKET_VALIDATION.md) | Partially implemented | Hypotheses and consent/interview protocol recorded; no customer interviews or demand findings. |
| [COST_AND_UNIT_ECONOMICS.md](COST_AND_UNIT_ECONOMICS.md) | Partially implemented | Nine synthetic source-reader process samples; full application, realistic load and monetary economics unmeasured. |
| [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) | Partially implemented | Existing desktop and source-only API instructions recorded; enterprise deployment/migrations not available. |

Existing companion latency/device/recovery regressions remain release gates. Do
not replace the working native shell, erase personal history or expand optional
model dependencies to tick a feature box. Continue public-source tool coverage
and lightweight host work only where it does not displace the first coherent
TradeOps workflow. Unavailable pilot data blocks customer claims, not local
implementation and synthetic QA.

## Completion protocol

For each increment: state its acceptance criterion, inspect existing modules,
implement a focused change, test real failure boundaries and relevant regression,
record measured results/remaining gaps, commit and push owned changes. For runtime
changes rebuild, exercise packaged behavior outside the repository, verify
upgrade/personal-data preservation and update the installer. Documentation-only
commits do not require a new binary or rewriting its source revision.
