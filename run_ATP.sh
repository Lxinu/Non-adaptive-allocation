#               70%-wanda
# llama1-7b    Best LLM ppl = 20.8629 when beta=0.010 
# llama1-13b   Best LLM ppl = 14.5834 when beta=0.006
# llama2-7b    Best LLM ppl = 21.9923 when beta=0.010
# llama2-13b   Best LLM ppl = 16.9856 when beta=0.006
# llama1-30b

#                80%-wanda
# llama1-7b    Best LLM ppl = 416.9408 when beta=0.012
# llama1-13b   Best LLM ppl = 103.4580 when beta=0.010
# llama2-7b    Best LLM ppl = 420.1119 when beta=0.008
# llama2-13b   Best LLM ppl = 238.1562 when beta=0.004
# llama1-30b

#                70%-sparsegpt
# llama1-7b    Best LLM ppl = 18.1794 when beta=0.008
# llama1-13b   Best LLM ppl = 12.7069 when beta=0.008
# llama2-7b    Best LLM ppl = 18.4311 when beta=0.010
# llama2-13b   Best LLM ppl = 13.4520 when beta=0.008
# llama1-30b

#                80%-sparsegpt
# llama1-7b    Best LLM ppl = 69.7820 when beta=0.010
# llama1-13b   Best LLM ppl = 42.8485 when beta=0.008
# llama2-7b    Best LLM ppl = 80.8876 when beta=0.010
# llama2-13b   Best LLM ppl = 49.4026 when beta=0.008
# llama1-30b

##################################################################################
#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

MODEL_ROOT="/root/dw2/lin"
SPARSITY=0.6
START_I=2
STEP_I=2
MAX_I=20

TMP_LOG_DIR="./tmp_atp_scan"
SAVE_ROOT="./save_model"
FINAL_LOG_ROOT="./logs/ATP"
mkdir -p "${TMP_LOG_DIR}" "${SAVE_ROOT}" "${FINAL_LOG_ROOT}"

model_list=(
#   "Llama-1-7B"
#   "Llama-2-7B"
#   "Llama-1-13B"
#   "Llama-2-13B"
    # "olmo-2-7B"
    "Llama-1-30B"
)
method_list=("wanda_ATP") #"sparsegpt_ATP"  "wanda_ATP" 

for model_name in "${model_list[@]}"; do
  MODEL="${MODEL_ROOT}/${model_name}"
  echo "====================================================="
  echo "===== Current model: ${model_name} ====="
  echo "====================================================="

  for pm in "${method_list[@]}"; do
    echo "---------------------------------------------"
    echo "===== Start scan ${pm} on ${model_name} ====="
    echo "---------------------------------------------"

    i="${START_I}"
    best_ppl=""
    best_beta=""
    prev_ppl=""
    rise_count=0
    # 连续几次上升就停止，这里设 2，你可以改成 1
    RISE_THRESH=2

    while true; do
        if (( i > MAX_I )); then
            echo "Reach max i=${MAX_I}, stop scan"
            break
        fi

        beta=$(awk -v i="$i" 'BEGIN{printf "%.3f", i/1000}')
        log="${TMP_LOG_DIR}/${model_name}_${pm}_beta_${beta}.log"
        echo "=== ${model_name} | ${pm} | beta=${beta} ==="

        python run.py \
            --model "$MODEL" \
            --prune_method "${pm}" \
            --sparsity_type unstructured \
            --sparsity_ratio "$SPARSITY" \
            --beta "$beta" \
            > "$log" 2>&1

        tail -n 15 "$log"

        if grep -q "Illegal beta" "$log"; then
            echo "Stop ${pm} scan: illegal beta ${beta}"
            break
        fi

        ppl=$(grep -a "wikitext perplexity" "$log" | tail -1 | tr -d '\r' | awk '{print $NF}')
        if [[ "$ppl" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
            echo "${pm} beta=${beta}   ppl=${ppl}"

            if [ -z "$best_ppl" ] || awk -v a="$ppl" -v b="$best_ppl" 'BEGIN{exit !(a<b)}'; then
                best_ppl="$ppl"
                best_beta="$beta"
                rise_count=0
            else
                # 当前 PPL 没有比最优更好，上升计数 +1
                rise_count=$((rise_count + 1))
                echo "PPL not improved, rise_count = ${rise_count}"
            fi

            prev_ppl="$ppl"

            # 连续上升次数达标，提前终止
            if (( rise_count >= RISE_THRESH )); then
                echo "PPL has risen continuously ${RISE_THRESH} times, stop early."
                break
            fi
        else
            echo "PPL parse failed for ${pm} beta=${beta}, skip this beta"
        fi

        i=$((i + STEP_I))
    done


    echo "---------------------------------------------"
    echo "${model_name} ${pm} Best PPL = ${best_ppl}, best_beta = ${best_beta}"
    echo "---------------------------------------------"

    # 关键校验：没有拿到有效 beta，直接跳过
    if [[ -z "$best_beta" ]]; then
        echo "WARNING: ${model_name} ${pm} no valid best_beta, skip final save & zero-shot!"
        continue
    fi

    echo "Rerun best beta: save model + eval_zero_shot"
    short_name=$(echo "$model_name" | tr '[:upper:]' '[:lower:]')
    ratio_pct=$(awk -v r="$SPARSITY" 'BEGIN{printf "%.0f", r*100}')
    save_dir="${SAVE_ROOT}/${short_name}-${pm}_beta${best_beta}_${ratio_pct}pct"
    final_log="${FINAL_LOG_ROOT}/${short_name}_${pm}_beta${best_beta}_${ratio_pct}pct.log"

    python run.py \
        --model "$MODEL" \
        --prune_method "${pm}" \
        --sparsity_type unstructured \
        --sparsity_ratio "$SPARSITY" \
        --beta "$best_beta" \
        --save_model "${save_dir}" \
        # --eval_zero_shot \
        > "$final_log" 2>&1

    echo "${model_name} ${pm} finished, saved at ${save_dir}"
    echo
  done
done

echo "All models & ATP methods finished."

