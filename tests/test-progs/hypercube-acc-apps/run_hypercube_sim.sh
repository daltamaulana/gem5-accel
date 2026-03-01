#!/usr/bin/env bash
set -euo pipefail

#***************************** Helper Function *****************************#
helper()
{
  echo "Usage: $(basename "$0") [options]"
  echo ""
  echo "Options:"
  echo "  --arch <x86|riscv>  Target ISA for gem5 and app build (default: x86)"
  echo "  --cube-shape <X,Y,Z> Cube shape (default: 3,3,3)"
  echo "  --op-mode <vi|vw|vo> Cube operation mode (default: vi)"
  echo "  --gem5-bin <path>    Path to gem5 binary (default: build/<ARCH>/gem5.opt)"
  echo "  --binary <path>      Guest test binary path (default: tests/test-progs/hypercube-acc-apps/bench)"
  echo "  --outdir <path>      gem5 output directory (default: m5out_hypercube)"
  echo "  --no-build           Skip rebuilding the test app"
  echo "  -h, --help           Show this help"
}

#*************************** Basic Configurations **************************#
# Set up paths
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONFIG_DIR="$ROOT_DIR/configs/hypercube_acc"
APP_DIR="$ROOT_DIR/tests/test-progs/hypercube-acc-apps"

# Default configuration values
ARCH="x86"
SHAPE="2,3,4"
MODE="vw"
TILING="row-wise"
OUTDIR="$ROOT_DIR/m5out_hypercube"
BUILD_APP=1
GEM5_BIN=""
BINARY_PATH="$APP_DIR/bench"

#***************************** Argument Parsing ****************************#
# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      ARCH="$2"
      shift 2
      ;;
    --cube-shape)
      SHAPE="$2"
      shift 2
      ;;
    --op-mode)
      MODE="$2"
      shift 2
      ;;
    --gem5-bin)
      GEM5_BIN="$2"
      shift 2
      ;;
    --binary)
      BINARY_PATH="$2"
      shift 2
      ;;
    --outdir)
      OUTDIR="$2"
      shift 2
      ;;
    --no-build)
      BUILD_APP=0
      shift
      ;;
    -h|--help)
      helper
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      helper
      exit 1
      ;;
  esac
done

#*************************** Argument Validation ***************************#
# Architecture
if [[ "$ARCH" != "riscv" && "$ARCH" != "x86" ]]; then
  echo "Error: --arch must be either 'riscv' or 'x86'" >&2
  exit 1
fi
# Cube shape
if [[ ! "$SHAPE" =~ ^[0-9]+,[0-9]+,[0-9]+$ ]]; then
  echo "Error: --cube-shape must match X,Y,Z with positive integers" >&2
  exit 1
fi
# Cube operation mode
if [[ "$MODE" != "vi" && "$MODE" != "vw" && "$MODE" != "vo" ]]; then
  echo "Error: --op-mode must be one of vi, vw, vo" >&2
  exit 1
fi
# Tiling scheme
if [[ "$TILING" != "inner" && "$TILING" != "outer" &&
  "$TILING" != "row-wise" ]]; then
  echo "Error: --tiling-scheme must be one of inner, outer, row-wise" >&2
  exit 1
fi
# Gem5 binary
if [[ -z "$GEM5_BIN" ]]; then
  if [[ "$ARCH" == "riscv" ]]; then
    GEM5_BIN="$ROOT_DIR/build/RISCV/gem5.opt"
  else
    GEM5_BIN="$ROOT_DIR/build/X86/gem5.opt"
  fi
fi
if [[ ! -x "$GEM5_BIN" ]]; then
  echo "Error: gem5 binary not found or not executable: $GEM5_BIN" >&2
  exit 1
fi
# System configuration
if [[ "$ARCH" == "riscv" ]]; then
  CONFIG_SCRIPT="$CONFIG_DIR/se-run-riscv.py"
else
  CONFIG_SCRIPT="$CONFIG_DIR/se-run-x86.py"
fi

#**************************** Program Execution ****************************#
# Build the test app if needed
if [[ "$BUILD_APP" -eq 1 ]]; then
  echo "[1/2] Building test app (arch=$ARCH)"
  if [[ "$ARCH" == "riscv" ]]; then
    make -C "$APP_DIR" clean all arch=riscv
  else
    make -C "$APP_DIR" clean all
  fi
fi

# Run the gem5 simulation
echo ""
echo "[2/2] Running gem5"
echo "  gem5      : $GEM5_BIN"
echo "  config    : $CONFIG_SCRIPT"
echo "  binary    : $BINARY_PATH"
echo "  cube shape: $SHAPE"
echo "  cube mode : $MODE"
echo "  tiling    : $TILING"
echo "  outdir    : $OUTDIR"
echo ""

"$GEM5_BIN" \
  --outdir="$OUTDIR" \
  --debug-flags=HyperCubeComp \
  "$CONFIG_SCRIPT" \
  --binary "$BINARY_PATH" \
  --cube-shape "$SHAPE" \
  --cube-op-mode "$MODE" \
  --tiling-scheme "$TILING"
