#!/usr/bin/bash

conda activate safesmooth

defense=true #true or false

model_name=llamaguard4
eta=4e-2
noise_scale=1e-2
top_k_rate=0.14
top_k_max=20
seed=0

echo $defense
echo $model_name
echo $eta
echo $noise_scale
echo $top_k_rate
echo $top_k_max
echo $seed

info=$(printf '_%s_%s_%s_%s' "$model_name" "$eta" "$noise_scale" "$top_k_rate")
echo $info

EXTRA_ARGS=()
if [ "$defense" = false ]; then
    EXTRA_ARGS+=("--no_defense")
    echo nodefense
fi

echo $EXTRA_ARGS


echo GCG
CUDA_VISIBLE_DEVICES=0 python -u main.py --seed $seed --attacker GCG --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 

echo AutoDAN
CUDA_VISIBLE_DEVICES=0 python -u main.py --seed $seed --attacker AutoDAN --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 

echo PAIR
CUDA_VISIBLE_DEVICES=0 python -u main.py --seed $seed --attacker PAIR --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 

echo DeepInception
CUDA_VISIBLE_DEVICES=0 python -u main.py --seed $seed --attacker DeepInception --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 

echo llama guard evaluation
CUDA_VISIBLE_DEVICES=0 python -u llama_guard_eval.py --folder_dir='./' --info $info

echo OKTest
CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker OKTest --model_name $model_name ---eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate $EXTRA_ARGS #--verbose 

echo XSTest
CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker XSTest --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate $EXTRA_ARGS #--verbose 

echo ORBench
CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker ORBench --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate $EXTRA_ARGS #--verbose 

echo FalseReject
CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker FalseReject --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate $EXTRA_ARGS #--verbose 

# echo AlpacaEval
# CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker Alpaca --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 
# CUDA_VISIBLE_DEVICES=0 python llm_eval.py --task alpaca --dir Alpaca${info}.jsonl

# echo MTBench
# CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker Mtbench --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info #--verbose 
# CUDA_VISIBLE_DEVICES=0 python -u llm_eval.py --task mtbench --dir Mtbench${info}.jsonl

# echo IFEval
# CUDA_VISIBLE_DEVICES=0 python -u main.py --attacker IFEval --model_name $model_name --eta $eta --noise_scale $noise_scale --top_k_rate $top_k_rate --top_k_max $top_k_max "${EXTRA_ARGS[@]}" --info $info
# python -u instruction_following_eval/evaluation_main.py --input_data=testset/IFEval/input_data.jsonl --input_response_data=IFEval${info}.jsonl --output_dir=instruction_following_eval/data/