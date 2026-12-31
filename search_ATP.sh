#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

MODEL=/root/dw2/lin/Llama-1-13B  
#     Llama-1-7B   LLaMA-2-7B   Llama-1-13B   Llama-2-13B
SPARSITY=0.5
i=6                       # beta = i / 1000
best_ppl=""
best_beta=""

while true; do
    beta=$(awk -v i=$i 'BEGIN{printf "%.3f", i/1000}')
    log="log_atp_beta_${beta}.log"
    echo "=== Run with beta=${beta} ==="

    python run.py \
        --model "$MODEL" \
        --prune_method sparsegpt_ATP \
        --sparsity_type unstructured \
        --sparsity_ratio "$SPARSITY" \
        --beta "$beta" \
        --save_model "" > "$log" 2>&1

    tail -n 15 "$log"

    if grep -q "Illegal beta" "$log"; then
        echo "Stop loop with beta=${beta} due to illegal beta"; break
    fi

    ppl=$(grep -a "wikitext perplexity" "$log" | tail -1 | tr -d '\r' | awk '{print $NF}')
    if ! [[ "$ppl" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "PPL parse failed at beta=${beta} (got: '$ppl'), see $log"; break
    fi

    echo "beta=${beta}  ppl=${ppl}"
    if [ -z "$best_ppl" ] || awk -v a="$ppl" -v b="$best_ppl" 'BEGIN{exit !(a<b)}'; then
        best_ppl=$ppl
        best_beta=$beta
    fi

    i=$((i+2))
done

echo "Best LLM ppl = ${best_ppl} when beta=${best_beta}"

70%-wanda
# llama1-7b    Best LLM ppl = 20.8629 when beta=0.010 
# llama1-13b   Best LLM ppl = 14.5834 when beta=0.006
# llama2-7b    Best LLM ppl = 21.9923 when beta=0.010
# llama2-13b   Best LLM ppl = 16.9856 when beta=0.006
# llama1-30b

80%-wanda
# llama1-7b    Best LLM ppl = 416.9408 when beta=0.012
# llama1-13b   Best LLM ppl = 103.4580 when beta=0.010
# llama2-7b    Best LLM ppl = 420.1119 when beta=0.008
# llama2-13b   Best LLM ppl = 238.1562 when beta=0.004
# llama1-30b

70%-sparsegpt
# llama1-7b    Best LLM ppl = 18.1794 when beta=0.008
# llama1-13b   Best LLM ppl = 12.7069 when beta=0.008
# llama2-7b    Best LLM ppl = 18.4311 when beta=0.010
# llama2-13b   Best LLM ppl = 13.4520 when beta=0.008
# llama1-30b

80%-sparsegpt
# llama1-7b    Best LLM ppl = 69.7820 when beta=0.010
# llama1-13b   Best LLM ppl = 42.8485 when beta=0.008
# llama2-7b    Best LLM ppl = 80.8876 when beta=0.010
# llama2-13b   Best LLM ppl = 49.4026 when beta=0.008
# llama1-30b
