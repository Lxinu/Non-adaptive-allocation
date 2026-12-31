##     Llama-1-7B   LLaMA-2-7B   Llama-1-13B   Llama-2-13B
#!/bin/bash
# export CUDA_VISIBLE_DEVICES=0

# MODEL=/root/dw2/lin/Llama-1-13B  
# #     Llama-1-7B   LLaMA-2-7B   Llama-1-13B   Llama-2-13B
# SPARSITY=0.5
# Prune_method=sparsegpt_sin
# beta=""

# nohup python run.py \
# --model /root/dw2/lin/LLaMA-2-7B \
#  --prune_method Prune_method\
#  --sparsity_ratio SPARSITY \
#  --sparsity_type unstructured \
#  --sparsity_shape sin \
#  --save_model ./save_model/llama2-7b-wanda_80% \
#  --beta beta\
#  --eval_zero_shot \
#  > wanda_80%_llama2-7b.log 2>&1

#     ppl=$(grep -a "wikitext perplexity" "$log" | tail -1 | tr -d '\r' | awk '{print $NF}')

#     echo "Best LLM ppl = ${best_ppl} when beta=${best_beta}"





export CUDA_VISIBLE_DEVICES=0

MODEL_ROOT="/root/dw2/lin"
SAVE_ROOT="./save_model"
LOG_ROOT="./logs/strategy"

model_names=(
  "Llama-1-7B" 
  "Llama-2-7B" 
  # "Llama-1-13B"    
  "Llama-2-13B"  
  # "Llama-1-30B"
  # "Llama-3-8B" 
  # "opt-6.7b"
  # "opt-1.3b"
  # "Llama-3-8B"
)
  # "Llama-1-7B"    "Llama-3-8B"
  # "Llama-1-13B"     "Llama-1-30B"
  # "Llama-2-13B"  "olmo-2-7B"
  # prune_base=("wanda" "sparsegpt" ) #"wanda_ww" "sparsegpt_ww" 
prune_base=("wanda_ours") 
# "sparsegpt_ours" "wanda_ours" "sparsegpt" "wanda" "sparsegpt_owl" "wanda_owl" "sparsegpt_dlp" "wanda_dlp"
shape_list=("step") 
# "sin" "sigmoid" "wide_sin" "stage3"
sparsity_ratios=(0.7) #0.7 0.8

mkdir -p "${SAVE_ROOT}" "${LOG_ROOT}"

run_all() {
  for model_name in "${model_names[@]}"; do
    model_path="${MODEL_ROOT}/${model_name}"
    short_name=$(echo "$model_name" | tr '[:upper:]' '[:lower:]' | sed 's/llama-/llama/g')

    for pm in "${prune_base[@]}"; do
      # 标记：这个方法是否需要 shape
      NEED_SHAPE="false"
      if [[ "$pm" == "sparsegpt_ours" || "$pm" == "wanda_ours" ]]; then
        NEED_SHAPE="true"
      fi

      if [[ "$NEED_SHAPE" == "true" ]]; then
        # 带 shape 循环
        for shape in "${shape_list[@]}"; do
          for ratio in "${sparsity_ratios[@]}"; do
            # 计算百分比，稳定输出整数
            
            ratio_pct=$(awk -v r="$ratio" 'BEGIN{printf "%.0f", r*100}')

            save_dir="${SAVE_ROOT}/${short_name}-${pm}_${shape}_${ratio_pct}%"
            log_file="${LOG_ROOT}/${pm}_${shape}_${ratio_pct}%_${short_name}.log"

            echo "===== Start ====="
            echo "Model:      ${model_path}"
            echo "Method:     ${pm}"
            echo "Shape:      ${shape}"
            echo "Sparsity:   ${ratio}"
            echo "Save:       ${save_dir}"
            echo "Log:        ${log_file}"

            python run_olmo.py \
              --model "${model_path}" \
              --prune_method "${pm}" \
              --sparsity_ratio "${ratio}" \
              --sparsity_type unstructured \
              --sparsity_shape "${shape}" \
              --save_model "${save_dir}" \
              # --eval_zero_shot \
              > "${log_file}" 2>&1

            ret=$?
            if [ "${ret}" -eq 0 ]; then
              ppl=$(grep -a "wikitext perplexity" "${log_file}" | tail -1 | awk '{print $NF}')
              echo "===== SUCCESS, PPL: ${ppl} ====="
            else
              echo "===== FAILED, return ${ret}, SKIP ====="
            fi
            echo
          done
        done
      else
        # owl / dlp 等：不循环 shape，不传 --sparsity_shape
        for ratio in "${sparsity_ratios[@]}"; do
        
          ratio_pct=$(awk -v r="$ratio" 'BEGIN{printf "%.0f", r*100}')
          save_dir="${SAVE_ROOT}/${short_name}-${pm}_${ratio_pct}%"
          log_file="${LOG_ROOT}/${pm}_${ratio_pct}%_${short_name}.log"

          echo "===== Start ====="
          echo "Model:      ${model_path}"
          echo "Method:     ${pm}"
          echo "Sparsity:   ${ratio_pct}%"
          echo "Save:       ${save_dir}"
          echo "Log:        ${log_file}"

          python run_olmo.py \
            --model "${model_path}" \
            --prune_method "${pm}" \
            --sparsity_ratio "${ratio}" \
            --sparsity_type unstructured \
            --save_model "${save_dir}" \
            # --eval_zero_shot \
            > "${log_file}" 2>&1

          ret=$?
          if [ "${ret}" -eq 0 ]; then
            ppl=$(grep -a "wikitext perplexity" "${log_file}" | tail -1 | awk '{print $NF}')
            echo "===== SUCCESS, PPL: ${ppl} ====="
          else
            echo "===== FAILED, return ${ret}, SKIP ====="
          fi
          echo
        done
      fi
    done
  done
}

run_all > ./strategy_step_k-20_2.log 2>&1 &
echo "Batch running in background, main log: ./batch_main.log"
echo "Watch: tail -f ./batch_main.log"

