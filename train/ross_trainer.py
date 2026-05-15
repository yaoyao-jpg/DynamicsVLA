from collections import defaultdict
import os
import torch

from transformers import Trainer


class RossTrainer(Trainer):
    """
    训练时在每个 optimizer step 输出一次你在 forward 里写的 _last_logs 的均值。
    同时保留 legacy 模型里额外模块的 checkpoint 保存行为。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._acc_sum = defaultdict(float)
        self._acc_n = 0
        self._micro_in_accum = 0  # 当前累积里的 micro-step 计数

    def _log_mean_and_reset(self):
        if self._acc_n == 0:
            return
        mean_logs = {k: (s / float(self._acc_n)) for k, s in self._acc_sum.items()}

        # 仅主进程写
        acc = getattr(self, "accelerator", None)
        is_main = acc.is_main_process if acc is not None else self.is_world_process_zero()
        if is_main:
            self.log(mean_logs)

        self._acc_sum.clear()
        self._acc_n = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)

        # 累积 forward 写入的 _last_logs
        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._acc_sum[k] += float(v)
                except Exception:
                    pass
            self._acc_n += 1

        # 统计当前累积内的 micro-step，并在到达 optimizer step 时输出
        self._micro_in_accum += 1
        gas = max(1, int(self.args.gradient_accumulation_steps))
        if self._micro_in_accum % gas == 0:
            self._log_mean_and_reset()

        return loss
    
    def _save(self, output_dir: str = None, state_dict=None):
        """
        覆盖保存方法，确保保存所有参数包括denoiser。
        这对于ROSS模型至关重要，因为denoiser是新增的模块。
        """
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        if self.args.should_save:
            # 获取完整的state_dict（如果没有提供）
            if state_dict is None:
                state_dict = self.model.state_dict()
            
            # 检查denoiser参数
            denoiser_keys = [k for k in state_dict.keys() if 'denoiser' in k]
            
            if self.is_world_process_zero():
                print(f"\n💾 保存checkpoint到: {output_dir}")
                print(f"   - 总参数数: {len(state_dict)}")
                print(f"   - Denoiser参数数: {len(denoiser_keys)}")
                
                if len(denoiser_keys) > 0:
                    print(f"   ✅ Denoiser参数将被保存")
                    # 打印关键参数的值（用于调试）
                    if 'denoiser.factor' in state_dict:
                        factor_val = state_dict['denoiser.factor'].item()
                        print(f"   - denoiser.factor = {factor_val:.8f}")
                        if abs(factor_val) < 1e-6:
                            print(f"      ⚠️  警告: factor值仍然为0，可能训练还未开始影响这个参数")
                    if 'denoiser.factor_a' in state_dict:
                        factor_a_val = state_dict['denoiser.factor_a'].item()
                        print(f"   - denoiser.factor_a = {factor_a_val:.8f}")
                        if abs(factor_a_val) < 1e-6:
                            print(f"      ⚠️  警告: factor_a值仍然为0")
                else:
                    print(f"   ❌ 警告: 没有找到denoiser参数！state_dict可能不完整")
                    print(f"   前10个键: {list(state_dict.keys())[:10]}")
            
            # 调用父类保存方法
            super()._save(output_dir, state_dict)
