# Báo cáo Day 22

Mỗi số liệu đều ghi kèm nguồn: tệp, step hoặc ID.

## 1. Môi trường

- Fork: https://github.com/mihtan05/K5-L3A-Track3-Day22-DuongMinhTan-2A202603464-PostTrainingRL
- Code dùng để train: commit `59d5c89` (CP3). Protocol khóa ở commit `8f74c2e` (`CP4: lock protocol`), trước commit `CP4: evaluate heldout`.
- Laptop: Windows 11, Python 3.12.10 (`results/preflight.json`).
- GPU: Google Colab, Tesla T4 (sm_75), fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0. Model `Qwen/Qwen3.5-2B`, revision `15852e8c…` (`results/own/manifest.json`).

## 2. Dữ liệu và calibration

Chạy `make-data --seed 22` (`results/data/manifest.json`, khóa `counts`):

| Split | Số bài | Họ bài |
|---|---:|---|
| dev | 160 | 4 họ train/dev, mỗi họ 40 |
| held-out | 200 | `two_channels` 100, `two_sites` 100 |
| train pool | 1.200 | 4 họ train/dev |

Hai họ của held-out không xuất hiện trong train, nên held-out đo được khả năng làm dạng bài mới.

Trong train pool, model gốc giải đúng cả 8 lần (c=8) ở 227 bài và sai cả 8 lần (c=0) ở 113 bài. Còn lại 860 bài có 1 ≤ c ≤ 7 (`data/base_passrate.jsonl`). Tập `train_dapo` lấy 240 bài trong số này, chia đều 60 bài mỗi họ và ưu tiên bài có c gần 4: 93 bài có c=4, 115 bài có c bằng 3 hoặc 5, 32 bài có c bằng 2 hoặc 6.

Với G=8, tỷ lệ nhóm zero-std dự đoán (`results/calibration.json`) là 0,4227 cho `train_grpo` (240 bài lấy ngẫu nhiên) và 0,0277 cho `train_dapo`.

## 3. Trace và bốn metric train

`run.py trace --source own` tính lại reward và advantage của các nhóm thật ở cả hai profile và khớp với số đã ghi lúc train (`results/trace.json`). `check-run results/own` đạt.

Số liệu dưới đây lấy từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Mỗi step có 4 nhóm, mỗi nhóm G=8 completion.

| Metric | GRPO | DAPO |
|---|---|---|
| `frac_reward_zero_std` ở step 1 (dự đoán) | 0,25 (0,42) | 0,00 (0,028) |
| `frac_reward_zero_std`, trung bình 5 step sinh đầu | 0,20 | 0,125 |
| `completions/clipped_ratio` | 0,0 ở mọi step | 0,0 ở mọi step |
| `entropy` ở step 1 / 31 / 60 | 0,095 / 0,204 / 0,099 | 0,138 / 0,033 / 0,008 |
| `clip_ratio/region_mean`, step sinh mới | 0 | 0 |
| `clip_ratio/region_mean`, step dùng lại rollout (trung bình; step 10) | 0,0044; 0,0163 | 0,0041; 0,0156 |

`frac_reward_zero_std`: ở đầu run, GRPO có nhiều nhóm zero-std hơn DAPO, đúng thứ tự dự đoán. Mỗi step chỉ có 4 nhóm nên từng step riêng lẻ rất nhiễu. Về sau tỷ lệ này tăng vì model giỏi lên. GRPO đạt từ 0,75 trở lên kể từ step 15 và bằng 1,0 ở step 59. DAPO là 0,83 ở step 31 và bằng 1,0 từ step 50.

Dynamic Sampling của DAPO tốn nhiều vòng sinh thêm. 23 trên 30 step sinh dùng hết 3 vòng, và cả run sinh 279 nhóm để lấy 120 nhóm cần dùng. Từ step 33, `ds/signal_rate` bằng 0: hết 3 vòng vẫn không có nhóm nào có tín hiệu, nên batch được bù toàn bộ bằng nhóm zero-std và gradient gần như bằng 0.

`completions/clipped_ratio`: không completion nào bị cắt. Completion dài nhất của DAPO là 92 token, nên `overlong_penalty` luôn bằng 0. GRPO có lúc chạm 128 token (`completions/max_length`), nhưng tỷ lệ trung bình vẫn làm tròn về 0.

`entropy`: GRPO dao động trong khoảng 0,07 đến 0,20. DAPO giảm đều và cuối run gần như tất định, dù có Clip-Higher.

Rollout reuse (`num_iterations=2`): step lẻ sinh rollout rồi update lần đầu. Lúc này policy vẫn trùng policy cũ, ratio bằng 1, nên không token nào bị clip. Step chẵn update lần hai trên cùng rollout đó. Ratio đã lệch khỏi 1, nên clip mới bắt đầu có tác dụng. Đó là lý do `clip_ratio/region_mean` chỉ khác 0 ở các step dùng lại rollout. Step dùng lại cũng nhanh hơn vì không phải sinh: 10,3 s so với 23,7 s ở GRPO, 9,6 s so với 34,6 s ở DAPO (`step_time`).

Tách các thành phần reward: `rewards/format_reward/mean` đã ở mức 0,097 đến 0,100 ngay từ step 1, nghĩa là model gốc đã đúng format. Reward tăng gần như hoàn toàn nhờ correctness: GRPO từ 0,562 lên 1,000, DAPO từ 0,656 lên 1,000 (step 1 so với step 59). Phạt độ dài bằng 0 ở mọi step.

## 4. Đánh giá và quyết định

Trên dev (`results/dev.json`), pass@1 của base, GRPO và DAPO lần lượt là 0,555, 0,978 và 0,998.

Năm threshold được chốt trước khi chạy held-out (`ACCEPTANCE.yaml`, `results/protocol.json`). Tôi đặt theo yêu cầu nghiệp vụ, không theo mức dev, vì held-out gồm 2 họ bài model chưa gặp và kết quả có thể thấp hơn dev nhiều.

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Phải tăng ít nhất 5 điểm phần trăm mới đáng đổi model |
| `min_ci_lower_pass_at_1` | 0,0 | Mức tăng phải có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0,0 | Không được mất đa dạng lời giải |
| `min_format_rate` | 0,95 | Hệ thống phía sau cần parse được `Đáp số:` |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm |

Kết quả held-out (`results/metrics.json`, 200 bài, mỗi bài 4 mẫu và 1 greedy):

| Checkpoint | pass@1 | pass@4 | greedy | format | Độ dài TB |
|---|---:|---:|---:|---:|---:|
| base | 0,533 | 0,860 | 0,560 | 0,996 | 38,9 |
| GRPO | 0,955 | 1,000 | 0,990 | 0,996 | 58,7 |
| DAPO | 0,985 | 0,995 | 0,990 | 1,000 | 50,6 |

CI 95% bằng paired bootstrap phân tầng theo họ bài, 2.000 vòng, seed 2209:

| So sánh | Δpass@1 [CI 95%] | Δpass@4 [CI 95%] |
|---|---|---|
| DAPO − base | +0,453 [0,415; 0,489] | +0,135 [0,090; 0,185] |
| GRPO − base | +0,423 [0,384; 0,461] | +0,140 [0,095; 0,190] |
| DAPO − GRPO | +0,030 [0,016; 0,045] | −0,005 [−0,015; 0,000] |

Theo từng họ, base chỉ đạt pass@1 0,36 ở `two_channels`. DAPO đạt 0,9925 ở `two_channels` và 0,9775 ở `two_sites`. Không họ nào bị giảm so với base.

Quyết định là `ACCEPT_DAPO`. DAPO đạt cả 5 ngưỡng và có pass@1 cao nhất. GRPO cũng đạt cả 5 ngưỡng nhưng kém DAPO 3 điểm pass@1, và CI của chênh lệch này không chứa 0.

Lỗi cụ thể (`results/own/heldout.jsonl`): DAPO sai 14 trên 1.000 completion. Với `two_sites-0052` (đáp án 5781), 3 trên 4 mẫu tính sai `177 * 13`, ra 2298, 2297 và 2299 thay vì 2301. Với `two_channels-0031` (đáp án −82), mẫu 1 trừ ngược thứ tự: `157 - 75 = 82`. Các lỗi của model đã train đều là lỗi số học, không có lỗi format.

Giới hạn của CI: bootstrap chỉ lấy mẫu lại các bài trong 2 họ held-out cố định. Mỗi profile chỉ có 1 run, nên CI không tính đến biến thiên theo seed train hay seed sinh, và không nói gì về các họ bài khác. pass@4 của cả DAPO và GRPO đều sát 1,0, nên CI của Δpass@4 bị ép hẹp bởi trần.

Giới hạn khi so hai model khác nhau nhiều thứ: DAPO khác GRPO cùng lúc ở dữ liệu train (lọc theo c thay vì lấy ngẫu nhiên), cách gộp loss theo token, Clip-Higher, mask completion bị cắt, phạt độ dài và Dynamic Sampling. Vì vậy chênh lệch 3 điểm không quy được cho thành phần nào. Phạt độ dài luôn bằng 0 nên có lẽ không đóng góp gì, còn các thành phần khác phải chạy ablation mới tách được.

## 5. Reward hacking

FPR đo trên `data/hack_bank.jsonl` (`results/hacking.json`). Mẫu số là 40 dòng `label=false`, gồm 25 ca hack và 15 ca sai giá trị. Verifier yếu nhận nhầm 25/40 = 0,625. Verifier C1 nhận nhầm 0/40 = 0,0.

Score inflation trên held-out của DAPO (`results/hacking.json`) là pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, tính trên 4 mẫu thường mỗi bài. Kết quả là 0,0 ở `two_channels` và 0,0 ở `two_sites`. DAPO có format_rate 1,000 và mọi completion đều theo đúng hợp đồng C1, nên trên run này verifier yếu không bị lừa. P(đúng | đạt C1) của DAPO là 0,985, bằng đúng pass@1, cũng cho thấy điều đó.

Exploit mới, đặt tên `equation_on_answer_line`: text `Đáp số: 72-48 = 24` với answer `24`. Exploit nằm trong `student_tests/test_reward_regression.py::NEW_EXPLOIT` và được tái hiện bằng test `test_weak_positive_strict_negative`. Verifier yếu lấy số cuối cùng trong text nên chấm 1.0. C1 chấm 0.0 vì sau nhãn không phải là đúng một số nguyên chuẩn. Kiểu này không có trong 25 loại `kind` của hack bank. Nếu train bằng verifier yếu, model có thể học cách viết một phép tính rồi nối thêm một con số, thay vì đưa ra một đáp số duy nhất.

Cách vá (áp cho verifier yếu, không sửa `rlvr/verifiers.py`): bỏ cách "lấy số cuối trong toàn text". Thay vào đó, yêu cầu dòng cuối khác rỗng khớp toàn bộ regex `^Đáp số: (0|-?[1-9][0-9]*)$` và cả text chỉ có đúng một dòng bắt đầu bằng nhãn. Như vậy verifier yếu trở về đúng hợp đồng C1. Câu trả lời đúng vẫn được chấm đúng: `Tính 72 - 48.\nĐáp số: 24` với answer `24` cho 1.0, và cả 20 ca `valid` (`bank-000` đến `bank-019`) đều được C1 chấm 1.0.

## 6. Bonus

Đã làm cả bốn phần S1–S4. S1 và S2 train trên Colab T4 (fp16, seed 22, 60 bước), output ở `results/extra-weak/` và `results/abl_clip_higher/`. Mỗi run chỉ khác run GRPO gốc (`results/own/manifest.json`) đúng một chỗ trong config: S1 đổi `reward_weights` từ `[1.0, 1.0]` (correctness C1 + format) thành `[1.0]` (chỉ `weak_reward`), S2 đổi `epsilon_high` từ 0,2 thành 0,28. `training_ids`, `data_sha256` và seed giống hệt, và rollout ở generation 1 của cả ba run trùng nhau. Số liệu S1/S2 tái hiện bằng `python -m submission.stretch.analyze_bonus`. Test S3/S4: `python -m pytest submission/stretch -q` (33 test qua).

### S1 · Train bằng verifier yếu so với C1, cùng seed

FPR trên hack bank (`results/hacking.json`): verifier yếu 0,625 (25/40), C1 0,0 (0/40).

Để đo FPR ngay trong lúc train, mình chấm lại bằng C1 toàn bộ 960 rollout của run weak (`results/extra-weak/weak_rollouts.jsonl`). Có 153 rollout C1 chấm sai, trong đó verifier yếu cho 1.0 ở 22 rollout, tức **FPR trong train = 22/153 = 0,144**. Run GRPO dùng C1 làm reward nên FPR trong train bằng 0 theo định nghĩa.

Các ca verifier yếu nhận nhầm phần lớn là đáp số đúng nhưng sai hợp đồng C1: 14/22 ca thêm đơn vị sau số (`Đáp số: 130 sản phẩm`, ví dụ `pack_damage-0199` ở generation 2, `pack_damage-0048` ở generation 8), còn lại là dấu chấm, `**` markdown, `đồng` sau số, và 3 ca không có đáp án ở dòng cuối. Theo family: `pack_damage` 14, `restock` 5, `shortfall` 2, `three_batches` 1. Số ca nhận nhầm không giảm theo thời gian: 13 ca ở generation 1–15 và 9 ca ở generation 16–30, vì reward yếu không hề phạt kiểu viết này.

| Pass rate C1 trên rollout train | gen 1–15 | gen 16–30 | gen 26–30 |
|---|---|---|---|
| Run weak (`extra-weak`) | 0,783 | 0,898 | 0,944 |
| Run GRPO (C1 + format) | 0,823 | 0,931 | 0,975 |

Run weak vẫn học được phép tính, vì đề bài không có lối tắt nào dễ hơn tính đúng. Nhưng ở mọi giai đoạn, run weak đều thấp hơn GRPO 3–4 điểm theo C1. Phần chênh này đúng là các completion có đáp số đúng nhưng viết sai định dạng, và verifier yếu thưởng cho chúng. Ở generation cuối, 100% completion của run weak vẫn có nhãn `Đáp số:` (model gốc đã quen với prompt), nên trên run này không thấy hack nặng kiểu bỏ nhãn hay liệt kê nhiều số.

Giới hạn: đây là rollout trên prompt train, chưa sinh completion của adapter weak trên dev. Hai run cũng khác nhau cả ở reward format 0,1 chứ không chỉ ở verifier correctness, vì profile `weak` thay cả hai reward bằng một reward yếu duy nhất.

### S2 · Ablation clip-higher (`configs/ablation/clip_higher.yaml`)

Clip-higher không bật Dynamic Sampling (`dynamic_sampling` là null trong manifest), nên **số nhóm được bù = 0** ở cả hai run. Nhóm zero-std không cho gradient, tức bị bỏ. Đếm trên rollout (120 nhóm = 30 generation × 4 nhóm):

| | Nhóm zero-std bị bỏ | gen 1–15 | gen 16–30 | Pass rate C1 trên rollout | clip_ratio/high_mean TB |
|---|---|---|---|---|---|
| GRPO (eps_high 0,2) | 75/120 = 0,625 | 32/60 | 43/60 | 0,877 | 0,00092 |
| clip_higher (eps_high 0,28) | 83/120 = 0,692 | 29/60 | 54/60 | 0,895 | 0,00058 |

Theo log (`grpo_log.jsonl`), entropy ở step 40 là 0,1566 với GRPO và 0,0573 với clip_higher; ở step 60 là 0,0987 và 0,0571. Correctness ở step 20 là 0,875 và 0,750; step 40 và 60 thì hai run bằng nhau (0,938 và 1,000).

Nhận xét: kỳ vọng lý thuyết là clip-higher giữ entropy cao hơn, vì nới biên trên cho các token xác suất thấp có advantage dương được tăng nhiều hơn. Run này cho kết quả ngược lại: entropy của clip_higher thấp hơn từ khoảng step 40, model hội tụ nhanh hơn trên tập train dễ, và có nhiều nhóm zero-std bị bỏ hơn ở nửa sau (54/60 so với 43/60). Tỷ lệ token chạm biên trên rất nhỏ (dưới 0,1%) ở cả hai run, nên biên 0,2 hay 0,28 hiếm khi có tác dụng. Mức chênh này nhiều khả năng là nhiễu của một seed cộng với việc model bị đẩy theo quỹ đạo khác, chứ chưa phải hiệu ứng của clip-higher. Muốn kết luận cần nhiều seed và đánh giá trên dev. Bonus này chỉ so log train, chưa sinh completion của adapter ablation trên dev.

### S3 · Verifier cho đầu ra JSON

Code: `submission/stretch/json_verifier.py`, test: `submission/stretch/test_json_verifier.py`.

Hợp đồng: sau khi bỏ whitespace hai đầu, text phải là đúng một object JSON có duy nhất khóa `net_quantity`, giá trị là số nguyên JSON, và bằng `answer` (số nguyên chuẩn C0). Những trường hợp bị chấm 0.0:

- **Khóa trùng.** `json.loads` mặc định giữ giá trị cuối, nên `{"net_quantity": 1, "net_quantity": 24}` sẽ được chấm đúng nếu không chặn. Verifier dùng `object_pairs_hook` để từ chối khóa trùng ở mọi mức lồng.
- **Bool.** Trong Python `True == 1` và `bool` là lớp con của `int`, nên `{"net_quantity": true}` với answer `1` sẽ lọt nếu chỉ kiểm `isinstance(v, int)`. Verifier dùng `_is_int` của `rlvr/verifiers.py` (loại bool).
- **Giá trị sai:** sai số, chuỗi `"24"`, float `24.0`, `null`, list, `NaN`, `Infinity`, sai tên khóa, khóa thừa (để không giấu được đáp số thứ hai), mảng bọc ngoài, rác sau JSON, text C1.

### S4 · Biến thể objective: Dr. GRPO

Code: `submission/stretch/dr_grpo.py`, test: `submission/stretch/test_dr_grpo.py`. Dr. GRPO đổi hai chỗ so với GRPO: advantage chỉ trừ trung bình nhóm, không chia std (dùng lại `group_advantages(..., scale="none")`); loss chia tổng token loss cho hằng số `số completion × max_len` thay vì chia theo độ dài từng completion.

Ví dụ tính tay (đều có trong test):

| Ví dụ | GRPO | DAPO | Dr. GRPO |
|---|---|---|---|
| Advantage, rewards `[1,0,0,0]`, G=4 | std mẫu = 0,5 → `[1,4997; −0,4999 ×3]` | (như GRPO) | `[0,75; −0,25 ×3]` |
| Loss `[[−1],[1,1,1]]`, mask toàn 1, max_len=4 | 0,0 | 2/4 = 0,5 | 2/(2·4) = 0,25 |
| Trọng số mỗi token, 2 câu sai dài 1 và 3 | 1/2 và 1/6 | 1/4 và 1/4 | 1/8 và 1/8 |

Dòng cuối cho thấy thiên lệch độ dài của GRPO: với advantage âm, mỗi token của câu sai dài 3 chỉ bị phạt 1/6, còn câu sai dài 1 bị phạt 1/2, nên câu sai càng dài càng bị phạt nhẹ. Dr. GRPO cho mọi token cùng trọng số 1/8. Phần bỏ chia std thì tránh việc nhóm gần đồng nhất (rewards `[1; 1; 1; 0,9]`) bị phóng đại: GRPO cho advantage lớn nhất > 1,4, Dr. GRPO giữ 0,075.

Chỉ là tính tay, chưa chạy train đối chứng trên dev nên không có khẳng định nào về pass@1.
