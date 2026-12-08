"""S3: verifier cho đầu ra JSON dạng {"net_quantity": <int>}.

Hợp đồng: sau khi bỏ whitespace hai đầu, text phải là đúng một object JSON
có duy nhất khóa "net_quantity", giá trị là int JSON (không bool, không
float, không chuỗi). Khóa trùng ở bất kỳ mức nào, NaN/Infinity hay JSON
sai cú pháp đều cho 0.0. answer phải là số nguyên chuẩn C0.
"""

import json

from rlvr.verifiers import _is_canonical, _is_int


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        # json.loads mặc định giữ giá trị cuối, nên {"x":1,"x":24} sẽ lừa được verifier.
        raise _Reject("duplicate key")
    return dict(pairs)


def _no_constant(name):
    raise _Reject(name)


def parse_json_answer(text):
    """Trả int net_quantity, hoặc None nếu text không đúng hợp đồng."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (ValueError, RecursionError):  # JSONDecodeError và _Reject đều là ValueError
        return None
    if not isinstance(obj, dict) or set(obj) != {"net_quantity"}:
        return None
    value = obj["net_quantity"]
    return value if _is_int(value) else None


def verify_json(text, answer):
    if not _is_canonical(answer):
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
