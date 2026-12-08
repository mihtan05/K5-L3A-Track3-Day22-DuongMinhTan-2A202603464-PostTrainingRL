import pytest

from submission.stretch.json_verifier import verify_json

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text", [
    '{"net_quantity": 24}',
    '  {"net_quantity":24}\n',
    '{\n  "net_quantity": 24\n}',
])
def test_valid_passes(text):
    assert verify_json(text, "24") == 1.0


def test_negative_and_zero():
    assert verify_json('{"net_quantity": -7}', "-7") == 1.0
    assert verify_json('{"net_quantity": 0}', "0") == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 1, "net_quantity": 24}',   # giá trị cuối đúng: json.loads thường sẽ cho qua
    '{"net_quantity": 24, "net_quantity": 24}',
    '{"net_quantity": {"a": 1, "a": 24}}',        # trùng khóa ở mức lồng
])
def test_duplicate_keys_rejected(text):
    assert verify_json(text, "24") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": true}',
    '{"net_quantity": false}',
])
def test_bool_rejected(text):
    # bool là lớp con của int trong Python: True == 1
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 25}',            # sai giá trị
    '{"net_quantity": "24"}',          # chuỗi
    '{"net_quantity": 24.0}',          # float
    '{"net_quantity": null}',
    '{"net_quantity": [24]}',
    '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}',
    '{"quantity": 24}',                # sai khóa
    '{"net_quantity": 24, "note": 25}',  # khóa thừa
    '[{"net_quantity": 24}]',
    '{"net_quantity": 24} 24',         # rác sau JSON
    'Đáp số: 24',
    '',
    None,
])
def test_wrong_rejected(text):
    assert verify_json(text, "24") == 0.0


@pytest.mark.parametrize("answer", ["024", "+24", " 24", 24, None])
def test_bad_answer_rejected(answer):
    assert verify_json('{"net_quantity": 24}', answer) == 0.0
