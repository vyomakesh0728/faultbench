# Isolated Steel-Metal Sandbox (`experimental/steel_metal`)

Standalone Apple Silicon Metal GPU runner for [`skild-ai/steel-metal`](https://github.com/skild-ai/steel-metal), kept strictly isolated from FaultBench's core Newton package.

## Why isolated

`steel-metal` exposes its own batched Metal runtime (`steel_metal.Sim`) rather than plugging into `newton.Model` / `SensorContact`. Keeping it under `experimental/steel_metal/` lets us benchmark batched Apple Silicon GPU stepping on FaultBench's canonical OpenUSD hardware assets without coupling core tasks to Swift/Metal build tooling.

## Setup (macOS Apple Silicon + Xcode 16+)

```bash
# Requires full Xcode 16+ (CommandLineTools-only SwiftPM may fail manifest linking on macOS betas)
git clone --depth 1 https://github.com/skild-ai/steel-metal.git experimental/steel_metal/vendor/steel-metal
cd experimental/steel_metal/vendor/steel-metal
swift build -c release --product SteelC
/Users/v/faultbench/.venv/bin/python -m pip install --no-deps -e ./python
```

## Run

```bash
.venv/bin/python experimental/steel_metal/run_rtx_pcb_metal.py --worlds 16 --steps 240
```
