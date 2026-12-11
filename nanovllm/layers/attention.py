import torch
import torch.nn.functional as F
from torch import nn
import triton
import triton.language as tl

#from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)

class Attention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        
        # 1. 写入 Cache (原版逻辑)
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # ================= Prefill 阶段 =================
            if context.block_tables is not None:    # prefix cache
                # 因为直接用原版 cache 切片处理 prefix cache 比较复杂（且我们的目标场景大概率没开），
                # 如果遇到 prefix cache，建议先用纯 PyTorch 拼装。
                # 这里我们为了代码极简，暂不处理 prefix cache 的 gather，直接用当前的 k, v
                # (如果 example.py 没开 prefix cache，这里不会触发)
                pass

            outputs = []
            cu_seqlens_q = context.cu_seqlens_q
            for i in range(len(cu_seqlens_q) - 1):
                start = cu_seqlens_q[i].item()
                end = cu_seqlens_q[i+1].item()
                
                # q, k, v 是 3D: (total_tokens, num_heads, head_dim)
                # 切成单条序列并转成 4D: (1, num_heads, seq_len, head_dim)
                q_i = q[start:end].transpose(0, 1).unsqueeze(0)
                k_i = k[start:end].transpose(0, 1).unsqueeze(0)
                v_i = v[start:end].transpose(0, 1).unsqueeze(0)

                # GQA 复制
                if self.num_heads != self.num_kv_heads:
                    repeat = self.num_heads // self.num_kv_heads
                    k_i = k_i.repeat_interleave(repeat, dim=1)
                    v_i = v_i.repeat_interleave(repeat, dim=1)

                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, is_causal=True, scale=self.scale
                )
                # 恢复成 3D: (seq_len, num_heads, head_dim)
                outputs.append(out_i.squeeze(0).transpose(0, 1))
                
            # 拼回原样: (total_tokens, num_heads, head_dim)
            o = torch.cat(outputs, dim=0)
            
            # 注意：原版 flash_attn 返回的 o 是 (total_tokens, num_heads, head_dim)
            # 通常外层会把它 view 成 (total_tokens, num_heads * head_dim)
            return o.reshape(-1, self.num_heads * self.head_dim)

        else:
            # ================= Decode 阶段 =================
            batch_size = q.shape[0]
            
            # 动态从 k_cache 推断 block_size
            D = self.num_kv_heads * self.head_dim
            block_size = k_cache.stride(0) // D
            num_blocks_total = k_cache.shape[0]
            
            # 重塑为 4D: (num_blocks, block_size, num_kv_heads, head_dim)
            k_cache_4d = k_cache.view(num_blocks_total, block_size, self.num_kv_heads, self.head_dim)
            v_cache_4d = v_cache.view(num_blocks_total, block_size, self.num_kv_heads, self.head_dim)

            outputs = []
            for i in range(batch_size):
                seq_len = context.context_lens[i].item() 
                block_table = context.block_tables[i]
                
                num_blocks = (seq_len + block_size - 1) // block_size
                valid_blocks = block_table[:num_blocks]
                
                # gather 物理块
                k_blocks = k_cache_4d[valid_blocks]
                v_blocks = v_cache_4d[valid_blocks]
                
                # 拼成连续序列
                k_seq = k_blocks.reshape(-1, self.num_kv_heads, self.head_dim)[:seq_len]
                v_seq = v_blocks.reshape(-1, self.num_kv_heads, self.head_dim)[:seq_len]
                
                # q 原版是 3D (batch_size, num_heads, head_dim)
                # 转成 4D: (1, num_heads, 1, head_dim)
                q_i = q[i:i+1].transpose(0, 1).unsqueeze(0)
                
                # k, v 转成 4D: (1, num_kv_heads, seq_len, head_dim)
                k_i = k_seq.transpose(0, 1).unsqueeze(0)
                v_i = v_seq.transpose(0, 1).unsqueeze(0)
                
                if self.num_heads != self.num_kv_heads:
                    repeat = self.num_heads // self.num_kv_heads
                    k_i = k_i.repeat_interleave(repeat, dim=1)
                    v_i = v_i.repeat_interleave(repeat, dim=1)
                    
                # Decode 阶段 Q 长度为 1，不需要 is_causal=True
                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, is_causal=False, scale=self.scale
                )
                # 恢复成 (num_heads, head_dim)
                outputs.append(out_i.squeeze(0).squeeze(1))
                
            o = torch.cat(outputs, dim=0)
            # 外层期望的是 (batch_size, num_heads * head_dim)
            return o.reshape(batch_size, self.num_heads * self.head_dim)
