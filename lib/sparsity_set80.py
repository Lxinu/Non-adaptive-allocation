import math
import torch
from .layerwrapper import WrappedGPT

SPAN = 0.30          # 峰谷跨度


def _half(target, min_s, max_s, span=SPAN):
    """半跨度：默认 span/2，靠近上下界时自动收缩，保证不越界"""
    return max(0.0, min(span / 2.0, target - min_s, max_s - target))


class SpectralSparsityManager:
    def __init__(self, model, inps, layers, nsamples, layer_kwargs, args, find_layers_func):
        self.model = model
        self.inps = inps
        self.layers = layers
        self.num_layers = len(layers)
        self.nsamples = nsamples
        self.layer_kwargs = layer_kwargs
        self.args = args
        self.find_layers = find_layers_func
        self.scores = None

    def _get_layer_stats(self, layer_idx, layer):
        subset = self.find_layers(layer)
        wrappers = {n: WrappedGPT(subset[n]) for n in subset}
        handles = [subset[n].register_forward_hook(
            lambda _, i, o, name=n: wrappers[name].add_batch(i[0].data, o.data))
            for n in subset]
        for j in range(self.nsamples):
            with torch.no_grad():
                layer(self.inps[j].unsqueeze(0), **self.layer_kwargs)
        [h.remove() for h in handles]
        return wrappers

    def get_sparsity(self, name, strategy='sin', amplitude=SPAN / 2, sensitivity=0.9):
        layer_idx = int(name.split('.')[0])
        target = self.args.sparsity_ratio
        N = self.num_layers
        rank_p = layer_idx / max(N - 1, 1)
        min_s = getattr(self.args, "min_sparsity", 0.0)
        max_s = getattr(self.args, "max_sparsity", 0.95)
        half = _half(target, min_s, max_s)

        if strategy == 'uniform':
            return target

        elif strategy == 'linear':
            # 步长由跨度反推：s_high - s_low = step*(N-1) = 2*half
            step = (2.0 * half) / max(N - 1, 1)
            first_term = target - step * (N - 1) / 2
            return first_term + layer_idx * step

        elif strategy == 'sin':
            return target + half * math.sin(math.pi / 2.0 * (2.0 * rank_p - 1.0))

        elif strategy == 'wide_sin':
            # 统一跨度后与 sin 等价（原版靠 [0.5,0.85] 夹窄来制造差异）
            return target + half * math.sin(math.pi / 2.0 * (2.0 * rank_p - 1.0))

        elif strategy == 'mix_sin':
            tail_num = getattr(self.args, "tail_num", 3)
            tail_sparsity = getattr(self.args, "tail_sparsity", None)
            front_num = N - tail_num
            if front_num <= 0:
                return target
            if tail_sparsity is None:
                # 未指定尾层值时，让尾层延续前端曲线的低端，跨度恰为 SPAN
                a = _half(target, min_s, max_s)
                front_target = target + tail_num * a / N
                tail_sparsity = front_target - a
            else:
                front_target = (N * target - tail_num * tail_sparsity) / max(front_num, 1)
                a = _half(front_target, min_s, max_s)
            if layer_idx >= (N - tail_num):
                return tail_sparsity
            rp = layer_idx / max(front_num - 1, 1)
            return max(min_s, min(max_s, front_target + a * math.sin(math.pi / 2.0 * (2.0 * rp - 1.0))))

        elif strategy == 'std_sigmoid':
            k = getattr(self.args, "sigmoid_k", 10.0)
            g = [1.0 / (1.0 + math.exp(-k * (j / max(N - 1, 1) - 0.5))) for j in range(N)]
            lo_g, hi_g = min(g), max(g)
            if hi_g - lo_g < 1e-9:
                return target
            z = 2.0 * (g[layer_idx] - lo_g) / (hi_g - lo_g) - 1.0   # 归一到 [-1, 1]
            return max(min_s, min(max_s, target + half * z))

        elif strategy == 'sigmoid':
            k = getattr(self.args, "sigmoid_k", 10.0)
            g = [1.0 / (1.0 + math.exp(-k * (j / max(N - 1, 1) - 0.5))) for j in range(N)]
            m = sum(g) / N
            c = [v - m for v in g]
            w = max(c) - min(c)
            amp = (2.0 * half / w) if w > 1e-9 else 0.0
            return max(min_s, min(max_s, target + amp * c[layer_idx]))

        elif strategy == 'sin_tail_drop':
            peak_pos = 0.75
            g = [-math.cos(math.pi * (j / max(N - 1, 1)) / peak_pos) for j in range(N)]
            gm = sum(g) / N
            return max(min_s, min(max_s, target + half * (g[layer_idx] - gm)))

        elif strategy == 'sin_cyclic':
            k = int(getattr(self.args, "sin_shift", 2))
            k = max(1, min(k, N - 1))
            j = (layer_idx + k) % N
            rp = j / max(N - 1, 1)
            return target + half * math.sin(math.pi / 2.0 * (2.0 * rp - 1.0))

        elif strategy == 'tan':
            # tan 在 [0,1] 上恰好从 -1 到 +1，系数取 half 即得跨度 0.30
            return max(min_s, min(max_s, target + half * math.tan((rank_p - 0.5) * (math.pi / 2.0))))

        elif strategy == 'layer_step':
            L = int(getattr(self.args, "step_pos", N // 2 - 1))
            n_low = min(L + 1, N)
            n_high = N - n_low
            if n_high <= 0:
                return target
            # 预算守恒 + 固定跨度联立：n_low*s_low + n_high*(s_low+SPAN) = N*target
            s_low = (target * N - 2.0 * half * n_high) / N
            s_low = max(min_s, min(max_s - 2.0 * half, s_low))
            return s_low if layer_idx < n_low else s_low + 2.0 * half

        elif strategy == 'stage3':
            n1 = max(1, N // 5)
            n_middle = N - 2 * n1
            shape = [-1.0] * n1
            if n_middle == 1:
                shape.append(0.0)
            elif n_middle > 1:
                shape += [-1.0 + 2.0 * j / (n_middle - 1) for j in range(n_middle)]
            shape += [1.0] * n1
            shape = (shape + [1.0] * N)[:N]
            shape_mean = sum(shape) / N
            c = [v - shape_mean for v in shape]
            w = max(c) - min(c)
            amp = (2.0 * half / w) if w > 1e-9 else 0.0
            return max(min_s, min(max_s, target + amp * c[layer_idx]))

        elif strategy == 'v_shape':
            p = getattr(self.args, "turn_ratio", 0.5)
            p = max(1e-4, min(1.0 - 1e-4, p))
            base = [(p - j / max(N - 1, 1)) / p if j / max(N - 1, 1) <= p
                    else (j / max(N - 1, 1) - p) / (1.0 - p) for j in range(N)]
            bm = sum(base) / N                       # 中心化，保证均值守恒
            alpha = 2.0 * half                       # base 范围 [0,1]，alpha 即峰谷跨度
            return max(min_s, min(max_s, target + alpha * (base[layer_idx] - bm)))

        elif strategy == 'inverted_v_shape':
            p = getattr(self.args, "turn_ratio", 0.5)
            p = max(1e-4, min(1.0 - 1e-4, p))
            base = [(j / max(N - 1, 1)) / p if j / max(N - 1, 1) <= p
                    else (1.0 - j / max(N - 1, 1)) / (1.0 - p) for j in range(N)]
            bm = sum(base) / N
            alpha = 2.0 * half
            return max(min_s, min(max_s, target + alpha * (base[layer_idx] - bm)))

        return target