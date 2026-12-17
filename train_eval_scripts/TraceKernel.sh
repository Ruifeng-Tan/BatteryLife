dataset=${1:-CALB}
root_path=${2:-./dataset}

python evaluate_trace.py \
  --dataset "$dataset" \
  --root_path "$root_path" \
  --ensemble
