# DSH Web approval checks

Install Playwright, Chromium and DSH 0.1.5-rc.3. Put `br` and `dsh` on `PATH`. Run the command from the repository root using a Python environment with Playwright.

```sh
CHROMIUM=/path/to/chrome python -I tests/integration/safety/accept_dsh.py
```

The test opens DSH Web in an isolated workspace and connects it to a local
model fixture. It checks approval, denial and replay, then saves screenshots
beside the script. For a running model, see [live model checks](REAL_DSH.md).
