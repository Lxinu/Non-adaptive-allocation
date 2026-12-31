import math
import torch

from .layerwrapper import WrappedGPT

class SpectralSparsityManager:
    # 修改 1：将 mask, pos 替换为单一的 layer_kwargs
    def __init__(self, model, inps, layers, nsamples, layer_kwargs, args, find_layers_func):
        self.model = model
        self.inps = inps
        self.layers = layers
        self.num_layers = len(layers)
        self.nsamples = nsamples
        self.layer_kwargs = layer_kwargs  # 修改 2：保存 kwargs 字典
        self.args = args
        self.find_layers = find_layers_func  
        self.scores = None

    def _get_layer_stats(self, layer_idx, layer):
        subset = self.find_layers(layer)
        wrappers = {n: WrappedGPT(subset[n]) for n in subset}
        handles = [subset[n].register_forward_hook(lambda _, i, o, name=n: wrappers[name].add_batch(i[0].data, o.data))
                   for n in subset]
        for j in range(self.nsamples):
            with torch.no_grad():
                # 修改 3：废弃 attention_mask=self.mask，直接使用 **self.layer_kwargs 解包
                layer(self.inps[j].unsqueeze(0), **self.layer_kwargs)
        [h.remove() for h in handles]
        return wrappers


    def get_sparsity(self, name, strategy='sin', amplitude = 0.1,sensitivity=0.9):
        layer_idx = int(name.split('.')[0])
        target = self.args.sparsity_ratio
        N = self.num_layers
        rank_p = layer_idx / max(N - 1, 1)
        # 2. 多种策略实现
        if strategy == 'uniform':
            return target

        elif strategy == 'ATP':
            """
                ATP剪枝复现
            """
            step=0.01
            first_term = target - (step * (N - 1)) / 2
            adapted_s = first_term + layer_idx * step
            return adapted_s
        #窄幅sin
        elif strategy == 'sin':
            adapted_s = target + amplitude * math.sin(math.pi / 2.0 * (2.0 * rank_p - 1.0))
            return  adapted_s
        #宽幅sin
        elif strategy == 'wide_sin':
                # low, high = 0.05, 0.95

                # target = max(low, min(high, target))
  
                # max_span = min(target - low, high - target) * sensitivity
                max_span = (3 * amplitude) /2
                adapted_s = target + max_span * math.sin(math.pi / 2.0 * (2.0 * rank_p - 1.0))
                
                return adapted_s
        elif strategy == 'mix_sin':
            # === 新增：尾层保护 + 前置层正弦分配策略 ===
            tail_num = getattr(self.args, "tail_num", 3)  # 可通过 args 传入，默认保护最后 4 层
            tail_sparsity = getattr(self.args, "tail_sparsity", 0.6) # 尾层固定稀疏度
            is_tail = layer_idx >= (N - tail_num)
            
            # 1. 尾层直接返回低稀疏度
            if is_tail:
                return tail_sparsity
                
            # 2. 前置层预算重算
            front_num = N - tail_num
            # 反推前置层必须达到的平均目标稀疏度，以确保全局守恒
            front_target = (N * target - tail_num * tail_sparsity) / max(front_num, 1)
            current_rank_p = layer_idx / max(front_num - 1, 1)
                
            # 4. 动态振幅计算与分配 (设置安全边界防止越界崩溃)
            min_s, max_s = 0.2, 0.9
            adapted_s = front_target + amplitude * math.sin(math.pi / 2.0 * (2.0 * current_rank_p - 1.0))
            
            return max(min_s, min(max_s, adapted_s))
        #标准sigmoid
        elif strategy == 'std_sigmoid': 
            """
            Standard Sigmoid-shaped Non-uniform Pruning

            Shallow layers: low sparsity
            Middle layers: rapid sparsity increase
            Tail layers: high sparsity

            """

            N = self.num_layers

            if N <= 1:
                return target

            # 1. Sigmoid parameters
            k = getattr(self.args, "sigmoid_k", 10.0)

            # 2. Sparsity range
            min_s = getattr(self.args, "min_sparsity", 0.01)
            max_s = getattr(self.args, "max_sparsity", 0.99)

            # 4. Standard sigmoid function
            sigmoid_value = 1.0 / (
                1.0 + math.exp(-k * (rank_p - 0.5))
            )

            # 5. Map sigmoid output to sparsity range
            adapted_s = ( min_s + (max_s - min_s) * sigmoid_value )
          
            return adapted_s
        
        elif strategy == 'sigmoid':
            min_s = getattr(self.args, "min_sparsity", 0.01)
            max_s = getattr(self.args, "max_sparsity", 0.99)
            k = getattr(self.args, "sigmoid_k", 10.0) # 形状陡峭度，超参，不是可训练参数

            # 先预先生成全层sigmoid shape
            shape = []
            for lidx in range(self.num_layers):
                rp = lidx / max(self.num_layers - 1, 1)
                sig = 1.0 / (1.0 + math.exp(-k*(rp - 0.5)))
                # 归一化到 [-0.5,0.5]，中心化前的原始形状
                shape.append(sig - 0.5)

            shape_mean = sum(shape) / self.num_layers
            centered_shape = [x - shape_mean for x in shape]

            amplitude = getattr(self.args, "sigmoid_amp", 0.2)
            # 安全振幅上限，防止越界，照搬stage3逻辑
            neg_dev = [x for x in centered_shape if x < 0]
            pos_dev = [x for x in centered_shape if x > 0]
            max_amp = float('inf')
            if neg_dev:
                max_amp = min(max_amp, (target - min_s) / abs(min(neg_dev)))
            if pos_dev:
                max_amp = min(max_amp, (max_s - target) / max(pos_dev))
            amplitude = max(0.0, min(amplitude, max_amp))

            adapted_s = target + amplitude * centered_shape[layer_idx]
            return adapted_s


        elif strategy == 'sin_tail_drop':
            amplitude = 0.1
            # max_span = min(target - 0.2, 0.8 - target) * sensitivity
            peak_pos = 0.75                      # 峰值位置，0.85 表示第 27 层左右
            theta = math.pi * rank_p / peak_pos
            adapted_s = target + amplitude * (-math.cos(theta))
            return max(0.2, min(0.9, adapted_s))
        
        elif strategy == 'sin_cyclic':
            
            """
            整条 sin 在 N 层上循环左移 k 层：
              第 i 层 = 原第 (i + k) % N 层
            因此最后 k 层 == 原始 sin 的前 k 层（最低的那 k 个值），均值严格守恒
            """
            N = self.num_layers
            if N <= 1:
                return target
            k     = int(getattr(self.args, "sin_shift", 2))     # 左移层数 = 尾部低稀疏层数
            k     = max(1, min(k, N - 1))
            amp   = getattr(self.args, "sin_amplitude", amplitude)
            min_s = getattr(self.args, "min_sparsity", 0.0)
            max_s = getattr(self.args, "max_sparsity", 1.0)

            j = (layer_idx + k) % N                  # 原层号
            rank_p = j / max(N - 1, 1)               # 原 sin 的归一化位置
            adapted_s = target + amp * math.sin(math.pi / 2.0 * (2.0 * rank_p - 1.0))
            return adapted_s

        elif strategy == 'tan':
            # 将 rank_p 映射到 [-pi/4, pi/4]
            angle = (rank_p - 0.5) * (math.pi / 2.0)
            adapted_s = target + (target * 0.5) * math.tan(angle)
            return max(0.1, min(0.9, adapted_s))

        elif strategy == 'layer_step':
            print(f"strategy:layer_step")
            N = len(self.layers)
            L = 20 
            # 10, 15, 20
            k = 2
            s_low = (target * N) / ((L + 1) + (N - L - 1) * k)
            s_high = s_low * k

            s_low = max(0.05, min(s_low, 0.95))
            s_high = max(0.05, min(s_high, 0.95))

            layer_idx = int(name.split('.')[0])
            return s_low if layer_idx <= L else s_high
        #首尾层均匀剪枝，中间层斜率上升
        elif strategy == 'stage3':
            """
            Three-Stage Ramp-Hold Pruning

            Stage 1: Low sparsity plateau 
            Stage 2: Linear sparsity increase 
            Stage 3: High sparsity plateau

            The mean layer sparsity is exactly equal to target.
            """

            N = self.num_layers

            if N <= 1:
                return target

            # 1. Divide the model into three regions
            
            n1 = N // 5
            n2 = N - n1
            n_middle = n2 - n1
            # 2. Construct the basic three-stage shape
            shape = []

            # Stage 1: Low sparsity plateau
            shape.extend([-1.0] * n1)

            # Stage 2: Linear increasing region
            if n_middle == 1:
                shape.append(0.0)
            elif n_middle > 1:
                for j in range(n_middle):
                    value = -1.0 + 2.0 * j / (n_middle - 1)
                    shape.append(value)

            # Stage 3: High sparsity plateau
            shape.extend([1.0] * (N - n2))

            # 3. Center the shape to guarantee global sparsity
            shape_mean = sum(shape) / N
            centered_shape = [
                x - shape_mean for x in shape
            ]

            # 4. Set amplitude
            amplitude = getattr(
                self.args, "ramp_amplitude", 0.1
            )

            # 5. Set sparsity boundaries
            min_s = getattr(self.args, "min_sparsity", 0.05)
            max_s = getattr(self.args, "max_sparsity", 0.95)

            # 6. Calculate the maximum feasible amplitude
            negative_devs = [
                x for x in centered_shape if x < 0
            ]
            positive_devs = [
                x for x in centered_shape if x > 0
            ]

            max_amplitude = float('inf')

            if negative_devs:
                max_amplitude = min(
                    max_amplitude,
                    (target - min_s) / abs(min(negative_devs))
                )

            if positive_devs:
                max_amplitude = min(
                    max_amplitude,
                    (max_s - target) / max(positive_devs)
                )

            amplitude = max(
                0.0, min(amplitude, max_amplitude)
            )

            # 7. Generate the final sparsity distribution
            adapted_s = (
                target + amplitude * centered_shape[layer_idx]
            )

            return adapted_s

        elif strategy == 'v_shape':
            N = len(self.layers)
            x = layer_idx / max(N - 1, 1) 
            
            p = getattr(self.args, "turn_ratio", 0.5)
            p = max(1e-4, min(1.0 - 1e-4, p))
            
            base_shape = (p - x) / p if x <= p else (x - p) / (1.0 - p)
            alpha = min(0.3, target, 1.0 - target) 
            
            adapted_s = target + alpha * (base_shape - 0.5)
            return max(0.05, min(0.95, adapted_s))

        elif strategy == 'inverted_v_shape':
            N = len(self.layers)
            x = layer_idx / max(N - 1, 1)
            
            p = getattr(self.args, "turn_ratio", 0.5)
            p = max(1e-4, min(1.0 - 1e-4, p))
            
            base_shape = x / p if x <= p else (1.0 - x) / (1.0 - p)
            alpha = min(0.3, target, 1.0 - target)
            adapted_s = target + alpha * (base_shape - 0.5)
            return max(0.05, min(0.95, adapted_s))

        return target