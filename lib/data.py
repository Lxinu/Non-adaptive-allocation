
import numpy as np
import random
import torch
from datasets import load_dataset
import os

# ============ 你本地的数据集路径（按实际文件名） ============
WIKITEXT2_PATH = "/root/dw2/lin/wanda/wikitext-2-raw-v1"
C4_TRAIN_PATH  = "/root/dw2/lin/wanda/c4/c4-train.00000-of-01024.json.gz"
C4_VAL_PATH    = "/root/dw2/lin/wanda/c4/c4-validation.00000-of-00008.json.gz"
# ============================================================

# 单条样本采样时最多尝试多少次，避免短文本导致死循环
MAX_SAMPLING_ATTEMPTS = 200


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    # ---- 用本地 parquet 加载（按你的真实文件名） ----
    traindata = load_dataset(
        'parquet',
        data_files={'train': os.path.join(WIKITEXT2_PATH, 'train-0000.parquet')},
        split='train'
    )
    testdata = load_dataset(
        'parquet',
        data_files={'test': os.path.join(WIKITEXT2_PATH, 'test-00000-of-00001.parquet')},
        split='test'
    )

    # ---- 训练集：按样本随机采样（与官方一致）----
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        attempts = 0
        while True:
            attempts += 1
            if attempts > MAX_SAMPLING_ATTEMPTS:
                print(f"[wikitext2] 采样 {attempts} 次未找到长度 >= {seqlen} 的样本，跳过该条")
                break
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        if attempts > MAX_SAMPLING_ATTEMPTS:
            continue
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    # ---- 测试集：官方做法 ----
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    return trainloader, testenc


def get_c4(nsamples, seed, seqlen, tokenizer):
    # ---- 用本地 json.gz 加载 ----
    traindata = load_dataset(
        'json',
        data_files={'train': C4_TRAIN_PATH},
        split='train',
        streaming=False
    )
    valdata = load_dataset(
        'json',
        data_files={'validation': C4_VAL_PATH},
        split='validation',
        streaming=False
    )

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        attempts = 0
        while True:
            attempts += 1
            if attempts > MAX_SAMPLING_ATTEMPTS:
                print(f"[c4] 采样 {attempts} 次未找到长度 >= {seqlen} 的样本，跳过该条")
                break
            i = random.randint(0, len(traindata) - 1)
            text = traindata[i]['text']
            # 粗筛：字符数太短直接跳过，避免 tokenize 开销
            if len(text) < seqlen * 2:
                continue
            trainenc = tokenizer(text, return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        if attempts > MAX_SAMPLING_ATTEMPTS:
            continue
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    valenc = TokenizerWrapper(valenc)
    return trainloader, valenc


def get_loaders(name, nsamples=64, seed=42, seqlen=512, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    elif "c4" in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)
    else:
        raise ValueError(f"Unsupported dataset: {name}")