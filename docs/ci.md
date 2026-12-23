# Continuous integration

[GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
runs the full unittest suite on pushes, pull requests, and manual requests.
The matrix uses Python 3.10 and 3.12 with the PyTorch 2.6.0 CPU wheel.
CUDA and Triton tests skip when GPU support is unavailable.

Upload `.github/workflows/tests.yml` at the repository root. The `.github`
folder is hidden on macOS; press `Cmd+Shift+.` in Finder to show it.
Then check the repository's Actions tab for the first run.

This workflow checks correctness and report logic. GPU measurements still
require a CUDA machine.
