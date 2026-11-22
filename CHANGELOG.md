# Changelog

All notable changes to this project are documented below.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-11-18

- Beatmap fixing and quality gate, enabled by default in `Audio2Beats`, `File2Beats`, `File2File` and the command-line tool (new `beat_this.model.beatmap_fix`, numpy only):
  - strict 4/4 output that starts on a downbeat
  - doubled hits are removed, and missing beats and beatless breakdowns are bridged
  - a single global bar phase
  - tracks that do not fit are rejected rather than repaired, and are reported in `last_report` and in a `.qc.json` file
- `Postprocessor(clean=True)`: the training and evaluation module keeps `clean=False`, so paper metrics are unchanged
- Command-line tool: `--no-clean`, `--skip-rejected`, `--qc-report`
- Command-line tool: `--touch-first` now creates missing output directories

## [1.1.0] - 2026-04-14

- Clarified installation instructions for madmom and mir_eval
- Load checkpoints with `weights_only=True` when supported
- Fix checkpoint downloads after server-side update
- Provide separate `infer_beat_numbers()` function
- Command-line tool: Support saving raw activations / logits
- Training script: Support resuming from previous checkpoint
- Migrate to pyproject.toml (thanks to @JacobLinCool)
- Support non-CUDA accelerator chips (thanks to @tillt)
- Published on PyPI (thanks to @MarvinSchenkel)

## [1.0] - 2024-10-18

- Initial release
