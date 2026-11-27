# Contributing

Thank you for helping. musicears is dual-licensed (AGPL-3.0-only and a commercial licence, see README), so
contributions need terms that allow both.

By submitting a contribution (code, documentation, data or other material) you confirm that:

1. you wrote it, or otherwise have the right to submit it under these terms;
2. it is licensed to everyone under AGPL-3.0-only; and
3. you grant the maintainer of this repository a perpetual, worldwide, non-exclusive, royalty-free, irrevocable
   licence to use, modify, sublicense and relicense it, including under commercial terms.

You keep the copyright in your contribution. If you cannot agree to point 3, please open an issue to discuss the
change instead of sending it.

Practical notes:

- Code, comments, docstrings and log messages are in English.
- Run `python -m pytest -q tests` (CPU only) before submitting; listening-model changes should also report the
  evaluation scripts in `eval/` before and after.
- Never commit model weights, sound libraries, audio, or material whose licence forbids redistribution.
