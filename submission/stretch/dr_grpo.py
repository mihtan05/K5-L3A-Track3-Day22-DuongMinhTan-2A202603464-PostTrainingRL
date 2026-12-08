"""S4: Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Hai thay đổi so với GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia std
   -> group_advantages(..., scale="none") đã có sẵn.
2. Loss chia cho hằng số (số completion * max_len), không chia theo độ dài
   từng completion -> mọi token có cùng trọng số, không có thiên lệch độ dài.
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards, G):
    return group_advantages(rewards, G, scale="none")


def dr_grpo_loss(per_token, mask, max_len):
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("completion dài hơn max_len.")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng phần kiểm tra hình dạng/kiểu
    if not per_token:
        return 0.0
    kept = math.fsum(x for row, bits in zip(per_token, mask) for x, b in zip(row, bits) if b)
    return kept / (len(per_token) * max_len)
