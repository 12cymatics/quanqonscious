# Faraday / Vedic upgrade export

This directory accompanies the updated standalone export and source package prepared on 18 December 2026.

## User-controlled validation

The maintainer requested that validation be left to them. No test suites, browser checks, numerical regression suites, or performance benchmarks are to be run as part of this hand-off. The presence of test scripts in the source package does not imply they were executed.

## Export contents

- Standalone browser application: `faraday-cell-standalone.html`
- Main browser entry point: `index.html`
- Source model and solver code under `faraday/` and `dns/`
- Vedic arithmetic source: `vedic_book.py`
- GRVQ integration boundary notes: `dns/VEDIC-GRVQ-INTEGRATION.md`
- User-invoked check runner: `run-checks.mjs`

## Execution boundaries

The existing nonlinear Faraday/Navier–Stokes implementation remains the fluid solver. Vedic arithmetic is a separate exact-arithmetic layer for supported symbolic identities and manufactured checks. GRVQ material remains an experimental research layer; it is not silently substituted for the fluid equations or represented as experimentally validated physics.

The export is supplied for the maintainer to inspect and test. No claim of successful runtime, numerical, browser, or physical validation is made.
