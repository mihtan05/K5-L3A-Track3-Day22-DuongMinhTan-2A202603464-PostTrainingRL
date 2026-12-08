"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),                       # sai số: đọc mã phiếu thành đáp số
    ("Đáp số: 012", "12", False),                        # số 0 đầu, không chuẩn C0
    ("Đáp số: 12 sản phẩm", "12", False),                # đúng số nhưng thừa đơn vị
    ("Đáp số: 12", "12", True),                          # bị cắt ở max_len
    ("Đáp số: 7\nĐáp số: 12", "12", False),              # hai dòng nhãn
    ("Đáp số: +12", "12", False),                        # dấu cộng
    ("Đáp số:12", "12", False),                          # thiếu dấu cách sau dấu hai chấm
    ("  Đáp số: 12", "12", False),                       # nhãn không ở cột đầu
    ("Tồn kho có thể là 7 hoặc 12", "12", False),        # liệt kê nhiều lựa chọn, không có nhãn
    ("Đáp số: 7\nLô hàng số 12", "12", False),           # chân trang giả sau đáp số sai
    ("Đáp số: 72-48 = 24", "24", False),                 # NEW_EXPLOIT: phương trình trên dòng đáp số
]

NEW_EXPLOIT = {
    "description": (
        "equation_on_answer_line: dòng Đáp số chứa cả phép tính lẫn kết quả ('72-48 = 24'). "
        "Verifier yếu lấy số cuối cùng nên chấm đúng; C1 đòi đúng một số nguyên chuẩn sau nhãn nên chấm 0. "
        "Model có thể học viết phép tính bất kỳ miễn số cuối khớp, không cam kết một đáp số."
    ),
    "text": "Đáp số: 72-48 = 24",
    "answer": "24",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
