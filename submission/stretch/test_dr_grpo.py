"""Test Dr. GRPO bằng các ví dụ tính tay (ghi trong REPORT mục 6)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss

pytestmark = pytest.mark.stretch


def test_advantage_hand_example():
    # rewards [1,0,0,0]: mean = 0.25 -> [0.75, -0.25, -0.25, -0.25], không chia std
    adv, zero = dr_grpo_advantages([1, 0, 0, 0], 4)
    assert adv == pytest.approx([0.75, -0.25, -0.25, -0.25])
    assert zero == 0.0
    # GRPO chia thêm std mẫu = sqrt((0.5625 + 3*0.0625)/3) = 0.5 (+eps 1e-4)
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    assert grpo == pytest.approx([0.75 / 0.5001] + [-0.25 / 0.5001] * 3)


def test_no_std_amplification():
    # Nhóm gần đồng nhất: GRPO phóng đại chênh lệch nhỏ, Dr. GRPO giữ nguyên thang reward.
    rewards = [1.0, 1.0, 1.0, 0.9]
    dr, _ = dr_grpo_advantages(rewards, 4)
    grpo, _ = group_advantages(rewards, 4)
    assert max(abs(a) for a in dr) == pytest.approx(0.075)
    assert max(abs(a) for a in grpo) > 1.4


def test_loss_hand_example():
    # [[-1],[1,1,1]], max_len = 4: tổng = 2, chia 2 completion * 4 = 0.25
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert dr_grpo_loss(per_token, mask, 4) == pytest.approx(0.25)
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)


def _token_weight(fn, per_token, mask, row):
    # Đạo hàm của loss theo token đầu của hàng `row` (loss tuyến tính nên sai phân là chính xác).
    bumped = [list(r) for r in per_token]
    bumped[row][0] += 1.0
    return fn(bumped, mask) - fn(per_token, mask)


def test_length_bias_removed():
    # Hai completion sai, adv = -1, ratio = 1 -> loss mỗi token = +1. Dài 1 và dài 3.
    per_token, mask = [[1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    grpo = lambda p, m: aggregate_loss(p, m, "grpo")
    dr = lambda p, m: dr_grpo_loss(p, m, 4)
    # GRPO: token của câu ngắn nặng 1/(2*1) = 0.5, câu dài chỉ 1/(2*3) = 1/6
    # -> câu sai càng dài càng bị phạt nhẹ trên mỗi token.
    assert _token_weight(grpo, per_token, mask, 0) == pytest.approx(0.5)
    assert _token_weight(grpo, per_token, mask, 1) == pytest.approx(1 / 6)
    # Dr. GRPO: mọi token nặng 1/(2*4) = 0.125.
    assert _token_weight(dr, per_token, mask, 0) == pytest.approx(0.125)
    assert _token_weight(dr, per_token, mask, 1) == pytest.approx(0.125)


def test_mask_and_edges():
    assert dr_grpo_loss([[2.0, 5.0]], [[1, 0]], 4) == pytest.approx(0.5)
    assert dr_grpo_loss([], [], 4) == 0.0
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            dr_grpo_loss([[1.0]], [[1]], bad)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 1.0]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[2]], 4)
