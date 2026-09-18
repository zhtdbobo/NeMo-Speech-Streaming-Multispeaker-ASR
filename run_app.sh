#!/bin/bash

# Override CONDA_BASE/CONDA_ENV/NEMO_ROOT if your local setup differs.
CONDA_BASE="${CONDA_BASE:-$HOME/anaconda3}"
CONDA_ENV="${CONDA_ENV:-base}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

NEMO_ROOT="${NEMO_ROOT:-/home/taejinp/projects/add_ms_nt35asr/NeMo}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PYTHONPATH=${NEMO_ROOT}:$PYTHONPATH

# PyTorch/Triton needs a C compiler when FlexAttention kernels are first JIT-compiled.
# Use the compiler linked into the active conda env so specs/sysroot headers are available.
CONDA_GCC="${CONDA_GCC:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc}"
CONDA_GXX="${CONDA_GXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++}"
if [[ -x "$CONDA_GCC" && -x "$CONDA_GXX" ]]; then
  export CC="$CONDA_GCC"
  export CXX="$CONDA_GXX"
  export PATH="$(dirname "$CONDA_GCC"):$(dirname "$CONDA_GXX"):$PATH"
  export LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

# Local Nemotron checkpoints are the defaults for this branch.
DIAR_MODEL=/pool/hf_models/Nemotron-3-Diarization/Nemotron-3-Diarization.nemo
ASR_MODEL=/pool/hf_models/nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo
TARGET_LANG="${TARGET_LANG:-auto}"

# Local checkpoint alternatives:
#DIAR_MODEL=/path/to/diar_streaming_sortformer_4spk-v2.1.nemo
#ASR_MODEL=/path/to/nemotron-3.5-asr-streaming-0.6b.nemo

# Run with the selected model references.
python3 app.py --diar_model "$DIAR_MODEL" --asr_model "$ASR_MODEL" --target_lang "$TARGET_LANG"
