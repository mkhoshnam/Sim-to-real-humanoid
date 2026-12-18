# source this before running GR00T on denver (GPU 1 only)
export PATH=$HOME/.local/bin:$PATH
unset VIRTUAL_ENV HF_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/dev/null   # denver token expired; replace with the user token later
export LD_LIBRARY_PATH=$HOME/Mohammad/vla/ffmpeg_env/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda-12.1
cd $HOME/Mohammad/vla/Isaac-GR00T
