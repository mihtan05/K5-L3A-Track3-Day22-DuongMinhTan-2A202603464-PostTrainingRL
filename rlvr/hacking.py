"""Quantify weak-verifier false positives and held-out inflation."""

import math

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        _require(row, bools=("label", "truncated"), strs=("text", "answer"))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    family_of, seen, deltas = {}, set(), {}
    for row in rows:
        _require(row, bools=("greedy",), strs=("checkpoint",))
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _require(row, bools=("truncated",), strs=("family", "id", "text", "answer"))
        if not isinstance(row.get("sample_idx"), int) or isinstance(row["sample_idx"], bool):
            raise ValueError("sample_idx phải là int.")
        if family_of.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ.")
        if (row["id"], row["sample_idx"]) in seen:
            raise ValueError(f"Trùng mẫu {row['id']}/{row['sample_idx']}.")
        seen.add((row["id"], row["sample_idx"]))
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas.setdefault(row["id"], []).append(delta)
    by_family = {}
    for task_id, values in deltas.items():
        by_family.setdefault(family_of[task_id], []).append(math.fsum(values) / len(values))
    return {family: math.fsum(v) / len(v) for family, v in sorted(by_family.items())}


def _require(row, bools=(), strs=()):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in bools:
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} phải là bool.")
    for key in strs:
        if not isinstance(row.get(key), str):
            raise ValueError(f"{key} phải là str.")
