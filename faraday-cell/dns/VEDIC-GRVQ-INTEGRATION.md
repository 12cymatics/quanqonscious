# Vedic arithmetic, GRVQ experiments, and the Faraday solver: execution boundary

## What is executable now

The project has three distinct computational layers. They are deliberately not
collapsed into one physical model:

1. **Exact Vedic arithmetic (`vedic_book.py`).** The library exposes 29 numbered
   catalogue entries. Its rational inputs and coefficient outputs are exact
   SymPy rationals. `dns/check-vedic-library.py` checks one independent exact
   example for each entry, additional algebraic identities, public dispatch,
   and rejection of invalid or floating-point inputs. The module is pinned by
   its Git blob hash in the verification programs.
2. **Faraday fluid and granular simulation.** The Navier–Stokes state is evolved
   on a finite spatial grid using numerical time integration. The C++/WebAssembly
   engine and JavaScript reference solve the documented discretisation. The
   granular model is a separate reduced model driven by the fluid surface; see
   `README.md` and `dns/MODEL.md` for its assumptions and omissions.
3. **GRVQ/quantum ansatz experiments.** These are research experiments with
   their own objectives, ansatz definitions, data, and verification. An exact
   classical simulation or ideal-circuit check must not be described as a
   physical quantum-hardware advantage. Keep their provenance and metrics
   separate from the Faraday solver's physical validation.

## Current connection to the fluid model

The Vedic module is used by exact manufactured-identity checks for pressure
coordinates and free-surface geometry. The 29-entry regression suite broadens
the arithmetic verification; it does **not** mean all 29 procedures are called
inside every Navier–Stokes timestep. The production solver does not modify
Newton's constant, the speed of light, Planck's constant, spacetime curvature,
or any other physical constant through a Vedic recurrence.

The Faraday solver remains the stated incompressible, constant-property,
single-liquid free-surface model. The additional GRVQ claims in research notes
(such as controllable gravitational coupling, singularity removal in black-hole
cores, entangled curvature sensors, or propulsion) are not implemented or
experimentally established by these files and must not be presented as outputs
of this simulator.

## Exact coefficient hand-off

`dns/vedic_bridge.py` supplies a narrow, executable interface for downstream
research code. Given a `vedic_book.Evaluation`, a caller supplies the target
model, target field, units, and the exact parameters used. The bridge emits:

- schema version and pinned source-book/module provenance;
- sutra ID, name, application, and printed-page references;
- exact input parameters and coefficient vectors as numerator/denominator
  string pairs;
- an SHA-256 digest over canonical UTF-8 JSON.

The bridge rejects floats, booleans, unsupported symbolic inputs, missing
metadata, and empty coefficient arrays. A receiving solver or quantum-ansatz
builder must verify the digest and source identity, check dimensions and units,
and declare any conversion from rational values to its numerical datatype.
The bridge itself does not alter the fluid solver or assert that a particular
coefficient set is physically appropriate.

## Evidence required before making stronger claims

- **Algorithmic speedup:** matched inputs, same objective and precision, warm-up,
  repeated runs, median/dispersion, profiling, and direct comparison against
  optimized conventional arithmetic/BLAS. Exactness by itself is not a speedup.
- **Fluid-model accuracy:** manufactured solutions, conservation and boundary
  residuals, mesh/time refinement, independent implementation comparisons,
  and comparison with measured apparatus data with uncertainty budgets.
- **Quantum advantage:** a precisely defined task and cost model, hardware runs
  with calibration/noise disclosure, classical state-of-the-art baselines, and
  reproducible statistical analysis. Ideal simulation is not hardware evidence.
- **GRVQ physical effects:** a dimensionally consistent theory, derivation from
  stated field equations, falsifiable predictions, and independent experiments.
  A regularizing ansatz or bounded numerical output is not by itself evidence
  that a physical singularity has been removed.

This separation is intentional: it lets exact arithmetic support research
without changing validated fluid equations or promoting untested hypotheses to
measured results.
