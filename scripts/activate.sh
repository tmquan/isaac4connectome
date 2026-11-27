# source this on a server:  source ~/isaac4connectome/scripts/activate.sh
# Activates conda env "i4c" and sets what Isaac Sim needs (same settings as the existing ~/isaacsim/activate.sh).
for _c in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" /opt/conda; do
  [ -f "$_c/etc/profile.d/conda.sh" ] && { . "$_c/etc/profile.d/conda.sh"; break; }
done
conda activate i4c || return 1 2>/dev/null || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
if [ "$(uname -m)" = "aarch64" ] && [ -f /lib/aarch64-linux-gnu/libgomp.so.1 ]; then
  case ":${LD_PRELOAD:-}:" in *libgomp.so.1*) ;; *) export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}/lib/aarch64-linux-gnu/libgomp.so.1" ;; esac
fi
export I4C_DATA="${I4C_DATA:-$([ -d /scratch/EM ] && echo /scratch/EM || echo "$HOME/data/EM")}"
export I4C_CACHE="${I4C_CACHE:-$HOME/data/i4c_cache}"
