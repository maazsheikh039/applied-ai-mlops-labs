#!/usr/bin/env bash
cd ~/dl-lab || exit 1
source .venv/bin/activate
echo '{"pixels":[1]}' > results/bad.json
pass=0; fail=0
check() {
  local desc="$1"; shift
  if "$@" >/dev/null 2>&1; then echo "[PASS] $desc"; pass=$((pass+1))
  else echo "[FAIL] $desc"; fail=$((fail+1)); fi
}
check "Setup: torch 2.3.1 CPU build, no CUDA" python -c "import torch; assert torch.__version__.startswith('2.3.1') and not torch.cuda.is_available()"
check "Task 1: manual gradient descent recovered w~3, b~2" python -c "import json; d=json.load(open('results/linreg.json')); assert abs(d['w']-3)<0.1 and abs(d['b']-2)<0.1"
check "Task 2: data pipeline sample grid exists" test -s results/sample_grid.png
check "Task 2: 55000/5000/10000 split" python -c "from common import get_loaders; t,v,s=get_loaders(); assert (len(t.dataset),len(v.dataset),len(s.dataset))==(55000,5000,10000)"
check "Task 3: MLP test accuracy >= 0.85" python -c "import json; assert json.load(open('results/mlp_metrics.json'))['test_acc']>=0.85"
check "Task 4: CNN architecture matches spec" python test_cnn_shapes.py
check "Task 4: CNN test acc >= 0.88 and beats MLP" python -c "import json; c=json.load(open('results/cnn_metrics.json'))['test_acc']; m=json.load(open('results/mlp_metrics.json'))['test_acc']; assert c>=0.88 and c>m"
check "Task 5: fixed training script val acc >= 0.82" python -c "assert float(open('results/debug_result.txt').read())>=0.82"
check "Task 6: regularisation reduced the generalisation gap" python -c "import csv; r={x['name']:x for x in csv.DictReader(open('results/experiments.csv'))}; assert float(r['no_reg']['gap'])>float(r['reg_aug']['gap']) and 'early_stop' in r"
check "Task 7: LSTM beats naive baseline by >= 20%" python -c "import json; d=json.load(open('results/lstm_metrics.json')); assert d['lstm_mse']<0.8*d['naive_mse']"
check "Task 8: ONNX parity < 1e-4" python -c "import json; assert json.load(open('results/onnx_parity.json'))['max_abs_diff']<1e-4"
check "Task 8: API /health responds" bash -c 'curl -sf http://localhost:8000/health | grep -q ok'
check "Task 8: API classifies test[0] as Ankle boot" bash -c 'curl -sf -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @results/request.json | jq -r .class_id | grep -qx 9'
check "Task 8: API rejects malformed input with 422" bash -c 'curl -s -o /dev/null -w "%{http_code}" -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @results/bad.json | grep -qx 422'
check "Task 8: API agrees with PyTorch on 50/50 images" python -c "import json; a=json.load(open('results/api_agreement.json')); assert a['agree']==a['total']==50"
echo "---"
echo "Passed: $pass Failed: $fail"
[ "$fail" -eq 0 ]
