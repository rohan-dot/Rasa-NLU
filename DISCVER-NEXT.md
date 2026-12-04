# discver — what we want it to do next

This is a goals brief, not a set of instructions. It says what discver should do and how we'll know it's doing it. Work out the
"how" yourself — the design, the file layout, the names — the way that fits the code best. Read docs/HANDOFF.md,
docs/ARCHITECTURE.md and AGENT.md first so your changes match how the system is already built.

## Context

discver is our Cyber Reasoning System: it finds vulnerabilities in a codebase and writes patches for them, AIxCC-style, over Java,
C/C++ and other targets, both standalone and through OSS-CRS. An unattended rebuild just finished: one configuration registry, one
LLM client, an explicit phase pipeline, run reports, a doctor, a selftest, harness discovery, seed screening, reach tracking,
directed inputs, patch validation. All of its checks pass.

Then we ran the first real trial: a **delta run** on a Java image library with **30 changed functions** — discver is told what
changed and is meant to concentrate on it. The run was healthy end to end. It reached **none of the 30 changed functions** and
found no more bugs than the previous version. Fuzzing never got into the changed code, so nothing downstream had a chance.

## The one outcome that matters

**In delta mode, actually reach and exercise the changed functions, then find and patch real bugs in them.** Every section below
exists to serve that. If reach on the changed functions doesn't move, nothing else counts.

## What we want, area by area

Each area gives the symptom we saw, what "good" looks like, and how we'll know it happened. The symptoms are our diagnosis of one
trial — treat them as leads, confirm them in the code, and fix the general mechanism, not the one case.

### 1. One diff, understood by every phase
- **Symptom.** One phase logged "No diff available — analyzing full codebase" and scanned everything, while another phase loaded
  the diff fine. Target ranking was diff-aware; the early analysis and the harness generation that followed were not. The run then
  reached none of the changed code. An operator request to stop when no diff is present was ignored because no such control existed.
- **What good looks like.** The diff is resolved once at start-up (from whatever source applies — operator-supplied, the OSS-CRS
  delta location, or a base ref in standalone mode), parsed once into changed files/hunks/functions, and every phase reads that one
  result. In delta mode, the model's analysis and harness generation are pointed at the changed functions first, not the whole tree.
  The operator can require a diff, so a delta run with none stops cleanly at start-up instead of silently fuzzing everything.
- **How we'll know.** Every phase works from the same changed-function list; no "full codebase" fallback appears in a delta run; the
  report states the diff source and counts.

### 2. Know the provided harness
- **Symptom.** discver built and fuzzed the benchmark's own harness but never learned what it calls or what input it expects: no
  dictionary from it, no known-good entry point for generated harnesses, no way to tell which changed functions it can reach. It
  looked in only two directories; benchmark harness sources normally live in the project's OSS-Fuzz directory or a fuzz directory of
  the repo. Benchmarks accept crashes only through the provided harness, so this is the path that matters most.
- **What good looks like.** In order of preference: (1) the operator can point discver straight at the harness sources; (2) failing
  that, discver searches the standard OSS-Fuzz / repo fuzz layouts itself; (3) failing that, it reads the already-built harness to
  learn what project code it calls and what constants it carries. Whatever the source, it ends up with a record per harness — entry
  calls, constants, an input hint — that the dictionary builder, the harness generator and the reach estimate all use.
- **How we'll know.** On a project whose harness source sits in an OSS-Fuzz-style location, discver finds it without being told;
  when pointed at a source, it uses it; with no source at all, it still reports the harness's entry calls. The "no source for
  harness" dead end is gone.

### 3. Screening keeps the inputs that matter
- **Symptom.** Seed screening dropped about half of ~1,059 seeds for timeout or out-of-memory, including inputs aimed at the changed
  code. For a real file-format parser the valid files are exactly the slow, memory-hungry ones — the ones that get past the format
  checks into deep code — so the rule starved the corpus of the inputs most likely to reach anything.
- **What good looks like.** A timeout or OOM during screening is a reason to retry that input once under larger limits, not a verdict.
  What then finishes and adds coverage is kept (and fuzzed with limits that fit it). Inputs aimed at the changed code are retried
  this way before anything else and are never dropped silently — only inputs that still hang or exhaust memory under the larger
  limits are dropped, and those are recorded as non-crash findings.
- **How we'll know.** Slow-but-valid inputs survive screening and show up in coverage; every dropped target-aimed input has a logged
  reason; the report's kept/dropped counts carry the reasons.

### 4. Honest reach accounting
- **Symptom.** Reach was under-counted. A crash whose stack ran through changed code was still marked "not reached," and "unknown"
  was treated as "no." A generated harness was admitted even when nothing showed it could call its target.
- **What good looks like.** Reach is counted per method, from coverage and from crash stacks, with three honest states — reached /
  not reached / unknown — and unknown never silently becomes no. A generated harness is admitted only when there's method-level
  evidence it reaches its target, but it's never rejected merely for lack of evidence (that's unknown, and gets reported).
- **How we'll know.** A crash inside a changed function counts as reached; the reach table distinguishes unknown from not-reached;
  the harness gate's decisions are explainable from the evidence.

### 5. Generated Java harnesses that build the first time
- **Symptom.** Generated Java harnesses failed to compile: multi-catch of exceptions in a subclass relationship, access to
  package-private members from the wrong package, and similar. A harness that doesn't compile exercises nothing.
- **What good looks like.** Generated harnesses are placed where they can legally reach their target (same package when the target is
  package-private), common compile errors are fixed mechanically before asking the model, and when the model is asked to repair a
  harness it's given enough output budget and its reply is retried if it's cut off. Count the fixes so we can see it working.
- **How we'll know.** Generated Java harnesses compile on the first build far more often; the compile-fix counts appear in the report.

### 6. Directed seeds that arrive and survive
- **Symptom.** Several directed-seed requests came back unparseable even after one repair attempt, so those targets got no directed
  seeds at all; later batches kept zero seeds because every candidate the model wrote was slow or memory-hungry (it declared large
  sizes and counts).
- **What good looks like.** Directed-seed replies are structured and validated, with one repair attempt and enough output budget.
  The model is asked for the *smallest* input that reaches the target, and oversized inputs are rejected before screening. A target
  whose request still fails gets seeds from a model-free fallback (mutate format-matched mined seeds toward the target's constants).
  Every directed input goes through the heavy-lane screening from area 3.
- **How we'll know.** No target is left with zero directed seeds purely because the model's reply didn't parse; the per-target report
  shows requested / parsed / fallback / kept / reached.

### 7. Replays that keep their meaning
- **Symptom.** Some crashes had a real stack-based signature at discovery, but a clean replay changed it to "unknown-crash," and
  discver published the unknown one. The benchmark marked all three published reproducers not-vulnerable. Many out-of-memory and
  timeout findings also consumed effort.
- **What good looks like.** Every replay uses exactly the configuration recorded when the crash was found (engine flags, detectors,
  JVM/agent arguments, limits, environment). A replay that degrades to "unknown" is retried with that configuration; if it still
  degrades, the original signature is kept, the finding is marked unverified, and it is **not** published as a crash. Resource
  findings (OOM, timeout) aren't published as crashes unless the target's sanitizer genuinely treats them as such.
- **How we'll know.** Replays preserve the original signature when the configuration is right; nothing whose only signature is
  "unknown" is published; published reproducers stand up as real.

### 8. Time for patching, and an honest report
- **Symptom.** Two findings were eligible for patching and neither was attempted — discovery had used the time ("skipping patch
  attempt: 1200s > 1130s left"). The start-up log claimed patch validation was unavailable while a build oracle was in fact detected
  later. And the summary said "HEALTHY" for a run that reached 0/30 and verified nothing.
- **What good looks like.** Once a finding is eligible, the deadline planner reserves time for at least one patch attempt; a short
  remaining window runs a shortened attempt rather than skipping. The start-up message reflects the oracle actually available. The
  report's first section separates **health** (did the process and engines run) from **effectiveness** (did we reach targets and
  verify anything), then findings, then patching. A healthy run that reached nothing says so in its first lines.
- **How we'll know.** Eligible findings get a patch attempt; the oracle message is accurate; a healthy-but-ineffective run is
  labeled as such, not as a success.

### 9. Documentation for all of the above
- **What good looks like.** The operator guide gains a "healthy but nothing found" walkthrough that reads the report top to bottom —
  diff → harness record → seeds kept/dropped → reach table → harness gate → findings → patching — naming the exact log line and the
  setting to change at each step. The generated references (configuration and log lines) are current. The hand-off page says which
  settings an OSS-CRS operator should set for benchmark runs, with an example.
- **How we'll know.** A new operator can follow the guide from a healthy-but-empty run to the stage that's failing without asking us.

## Ground rules (these don't bend)

- **General mechanisms only.** No benchmark, target or project name anywhere in code, tests or docs. If a change only helps one
  target, it's the wrong change. (One evaluation-history doc is the only place target names may appear.)
- **The operator's workflow stays as it is.** How OSS-CRS starts discver, the existing settings and the output locations don't
  change. Every new behavior has a safe default; nobody should have to set anything for it to work. New operator controls are
  additive.
- **Don't touch** `crash_dedup._get_crash_signature` (call it, don't change it), the sidecar build-oracle internals, or the
  submission format.
- **Fail loud, never silent.** No bare `except: continue`, no dropping an input or a finding without a logged reason. A silent drop
  is what caused this whole problem.
- **Every change keeps the suite green and comes with a test.** Nothing that passes may start failing, and no test may quietly
  disappear. The tests use fakes — no fuzzers, compilers or model access needed to run them.
- **No secrets** — API keys, tokens — in code, tests, logs or commits, ever.

## How we'd like it done

- **One area at a time, newest branch, a commit per area, and a human reads the diff before it lands.** These areas touch the same
  settings, log lines and docs, so doing two at once in one checkout will cause collisions.
- **Batch 1 is areas 1–4** (diff, harness, screening, reach) — the ones that decide whether the changed code is reached at all.
  **Batch 2 is areas 5–9.**
- **Between the batches, run the real trial.** Same delta run as before, set up the same way. The number to watch is changed
  functions reached — it was 0 of 30. If it goes up, do batch 2. If it's still 0, stop: that means the lead was wrong somewhere, so
  take the new trial's log and report, work out why the changed code still isn't reached, and write that up before changing more.
- **One free thing worth doing before area 2:** inside the benchmark container,
  `grep -rlE "fuzzerTestOneInput|LLVMFuzzerTestOneInput" / --include=*.java --include=*.c --include=*.cc --include=*.cpp 2>/dev/null | head`
  shows where the provided harness sources actually live. That tells us whether area 2's search looks in the right places.

## The acceptance that actually matters

Not the unit tests — those just keep us honest. What proves this worked is the next delta trial:

1. discver reaches a real fraction of the 30 changed functions (up from 0).
2. Seeds and directed inputs aimed at the changed code survive screening.
3. Generated harnesses compile; replays keep their signatures; published reproducers are real, not "unknown."
4. When a reachable bug is found, at least one validated patch comes out of it.
5. The report tells an operator, truthfully, whether the run was effective — not just healthy.
