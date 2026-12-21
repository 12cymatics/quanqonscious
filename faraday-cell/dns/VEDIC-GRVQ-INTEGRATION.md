# Vedic arithmetic, Faraday fluid dynamics and GRVQ research boundaries

## Three distinct computational layers

The repository now contains three related but non-interchangeable layers:

1. **Book-derived exact arithmetic.** `vedic_book.py` catalogs 16 sutras and 13 sub-sutras. Its numbered methods are callable through `evaluate(sid, ...)`. The new `dns/check-vedic-library.py` independently exercises all 29 entries, checks exact rational outputs and dispatcher identity, verifies algebraic examples, and checks rejection of invalid domains and floating-point operands. The test pins the exact Git blob of the source module.
2. **Vedic polynomial constructions used by the Faraday solver.** The current JavaScript implementation is in `dns/vedic-polynomial.js`, `dns/vedic-stencils.js`, `dns/vedic-operators.js`, and `dns/vedic-fluid.js`. The current integration, evolution and fluid suites test construction and consumption of these values by the JavaScript and C++/WebAssembly solver paths. `docs/BOOK_POLYNOMIAL_METHODS.md` and `docs/TRUE_SUTRA_REGISTER.md` distinguish the book's named procedures from the project's derived polynomial extensions. They are the source of truth for that mapping.
3. **GRVQ and quantum-ansatz research.** The ansatz experiments, objective comparisons and quantum-circuit verification have separate code, data and assumptions. Exact classical arithmetic or ideal-circuit simulation is not evidence of a physical quantum-hardware advantage. Their metrics must not be mixed with Faraday solver validation.

## What the Vedic integration does — and does not do

The current Faraday code uses polynomial constructions and their coefficients in its numerical machinery. That integration is exercised by the repository's Vedic integration, evolution and fluid suites. The standalone Python book library is an exact arithmetic source and independent test target; it is not called from each Navier–Stokes timestep.

The fluid model remains the documented incompressible, constant-property liquid model in a rigid circular vessel, with its stated free-surface and wall/contact assumptions. Using an exact arithmetic identity to construct a numerical stencil does not change the underlying physical laws. The implementation does not use Vedic recurrences to vary Newton's constant, the speed of light or Planck's constant, nor does it demonstrate spacetime curvature control, black-hole singularity removal, propulsion, or entangled curvature sensors.

The user's research notes contain such GRVQ concepts and claims, but those are not established by the current simulator source, its numerical regression tests, or the cited Faraday experiments. They remain hypotheses or proposed research directions until supported by a consistent derivation, independent replication and appropriate experiments.

## Exact coefficient interchange contract

`dns/vedic_bridge.py` exposes a narrow interface for downstream numerical and quantum-ansatz experiments. It accepts a `vedic_book.Evaluation` plus an explicit target model, field, units and exact input parameters. It produces a versioned JSON record containing:

- the schema version and pinned `vedic_book.py` Git blob identity;
- the sutra ID, name, application and printed-page references;
- the target model/field/units and exact parameter values;
- coefficient numerators and denominators represented as decimal strings;
- a SHA-256 digest of canonical UTF-8 JSON.

The bridge rejects binary floats, booleans, missing metadata, empty coefficient arrays and a source file whose content no longer matches the pinned blob. A receiver should verify the digest and source identity, check units and dimensions against its own model, and document any conversion to binary64 or a quantum circuit's finite parameter representation. The bridge does not assert that a coefficient is physically appropriate for an arbitrary model.

## Evidence required for stronger claims

- **Performance:** compare the same workload, input sizes, precision and output contract against optimized conventional arithmetic and BLAS; record hardware, warm-up, repeated timings, dispersion and profiling. Exactness is not a speed benchmark.
- **Fluid validity:** use independent manufactured solutions, conservation and boundary residuals, spatial and temporal refinement, independent solver comparisons and measured apparatus data with calibration and uncertainty budgets.
- **Quantum advantage:** specify a task and cost model, compare against the best relevant classical baseline, disclose hardware calibration/noise and run reproducible experiments with statistical analysis. Ideal simulation is not hardware evidence.
- **GRVQ physical effects:** state a dimensionally consistent theory, derive predictions from explicit field equations, identify falsifiable measurements and obtain independent experimental evidence. A bounded ansatz or a numerically regular output is not by itself proof of physical singularity removal.

This separation lets exact Vedic arithmetic support the existing solver and future experiments without altering validated fluid equations or turning untested research hypotheses into measured claims.
