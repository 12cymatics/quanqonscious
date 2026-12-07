# Sonic Geometric Environment

A browser-based integration shell for the existing Cymatica/Faraday and toroidal-hypercube work.

## Run

Serve the repository root over HTTP (for example, `python3 -m http.server 8000`) and open:

`/sonic-geometric-environment/index.html`

The Faraday and hypercube tabs load the existing applications from their repository paths. No new third-party package is required; the shell uses browser-native Canvas 2D and Web Audio APIs.

## Current implementation

- 180 BPM default tempo; adjustable from 60–240 BPM.
- Local audio-file playback and live FFT analysis through Web Audio. The media-element source is created for each newly selected file, while the analyser graph is retained across stop/restart.
- 4D tesseract vertex/edge construction, four-plane rotation and perspective projection.
- Audio-reactive cymatic-style radial field and screen-space projection rays.
- Links into the existing Faraday basin application and toroidal hypercube viewer.
- Responsive controls and a reduced-motion-by-design visual approach (no strobe).

## Integration boundary

This first shell reuses the existing applications as separate modules; it does not modify their numerical solvers or claim that audio data is already injected into the Faraday fluid state or hypercube engine. A subsequent engine bridge should use an explicit, versioned message contract and map measured audio features to documented simulation parameters. The visual ray effect is not laser hardware control; physical laser projection requires a separate safety-rated controller and professional installation.

## Verification

The committed file was fetched back from GitHub after creation and checked for the audio-analysis path, 4D rotation implementation, both module routes and disabled strobe status. Browser execution, audio-device compatibility, and the two embedded module views still require runtime testing on the target deployment host.
