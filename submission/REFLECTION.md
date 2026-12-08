# Phản tư (reflection) Day 22

## 1. Xác suất zero-std với p̂ = 0,95 và G = 8

> Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU.

P = 0,95⁸ + 0,05⁸ ≈ 0,6634 (`rlvr/data.py::zero_std_prob`). Trong nhóm zero-std, 8 completion có cùng reward, nên advantage (r − mean)/(std + eps) bằng 0 cho cả 8. Với beta = 0 thì không còn số hạng KL, nên gradient của cả nhóm bằng 0.

So với log: dự đoán ở step 1 là 0,4227 cho GRPO và 0,0277 cho DAPO (`results/calibration.json`). Số đo được ở step 1 là 0,25 và 0,00, còn trung bình 5 step sinh đầu là 0,20 và 0,125 (`results/own/*_log.jsonl`). GRPO cao hơn DAPO đúng như dự đoán, nhưng mỗi step chỉ có 4 nhóm nên số đo rất nhiễu. Về cuối run, khi tỷ lệ đúng của model lên tới 0,95 đến 1,0, tỷ lệ zero-std của cả hai profile tăng lên 0,75 đến 1,0. Điều này khớp với công thức trên: p̂ càng gần 1 thì nhóm càng dễ đồng điểm.

## 2. Điểm tăng nhờ format hay nhờ tính đúng

> Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU.

Điểm tăng chủ yếu nhờ tính đúng hơn. Trên held-out (`results/own/heldout.jsonl`, 800 mẫu thường mỗi checkpoint):

| Checkpoint | Tỷ lệ đạt format C1 | P(đúng \| đạt C1) |
|---|---:|---:|
| base | 0,995 | 0,535 |
| GRPO | 0,995 | 0,960 |
| DAPO | 1,000 | 0,985 |

Tỷ lệ đạt format gần như không đổi, còn độ chính xác trên các completion đúng format tăng gần gấp đôi. Log train cho thấy điều tương tự: `rewards/format_reward/mean` đã ở mức 0,097 đến 0,100 từ step 1, trong khi correctness tăng từ 0,56 lên 1,00 ở GRPO và từ 0,66 lên 1,00 ở DAPO.

## 3. Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau

> Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU.

pass@1 là xác suất một mẫu đúng. pass@4 là xác suất có ít nhất một trong 4 mẫu đúng, nên nó có lợi cho model sinh ra nhiều lời giải khác nhau. RL làm phân phối của model hẹp lại: pass@1 tăng, nhưng với bài model đã quen làm sai thì cả 4 mẫu cùng sai.

Trên held-out, DAPO hơn GRPO ở pass@1 (0,985 so với 0,955) nhưng kém nhẹ ở pass@4 (0,995 so với 1,000; Δ = −0,005, CI [−0,015; 0,000]). Entropy ở step 60 của DAPO là 0,008, của GRPO là 0,099. DAPO gần như tất định, nên với `two_sites-0052` nó lặp lại cùng một lỗi nhân ở 3 trên 4 mẫu. GRPO phân tán hơn, nên bài nào cũng có ít nhất một mẫu đúng.

## 4. CI của DAPO − GRPO và cỡ mẫu

> CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm.

Theo `results/metrics.json`, Δpass@1 = +0,030 với CI [0,016; 0,045], không chứa 0. Δpass@4 = −0,005 với CI [−0,015; 0,000], chạm 0.

Ước lượng sai số chuẩn: nếu pass@1 khoảng 0,5 thì SE của một model trên 200 bài là √(0,25/200) ≈ 0,035. Khi so hai model trên cùng các bài, SE(Δ) ≈ √(q/n), với q là tỷ lệ bài mà hai model cho kết quả khác nhau. Ở run này cả hai model đều gần trần nên q nhỏ, và CI chỉ rộng khoảng ±1,5 điểm.

Cỡ mẫu: giả sử q ≈ 0,2, để phát hiện Δ = 0,03 với α = 0,05 và power 80% cần n ≈ (1,96 + 0,84)² × q / 0,03² ≈ 7,84 × 0,2 / 0,0009 ≈ 1.740 bài. Phép tính này giả định các bài độc lập với nhau, q không đổi, và bỏ qua biến thiên giữa các seed train. Mỗi profile chỉ có 1 run, nên CI ở trên đánh giá thấp độ bất định thật.

## 5. Kết luận được đến đâu khi nhiều thứ cùng đổi

> Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì?

Chỉ kết luận được cho cả gói cấu hình: với seed 22, cấu hình DAPO cho pass@1 cao hơn GRPO 3 điểm trên held-out này. Không thể nói thành phần nào tạo ra chênh lệch đó. Có hai thành phần có lẽ không đóng góp gì. Phạt độ dài luôn bằng 0 và không completion DAPO nào bị cắt. Dynamic Sampling hết tác dụng từ step 33, khi `ds/signal_rate` về 0.

Phép đối chứng kế tiếp là ablation: thêm đúng một thành phần vào GRPO, giữ nguyên seed và 60 step (`configs/ablation/`). Tôi sẽ chạy trước `offline_sampling` (chỉ đổi dữ liệu sang `train_dapo`) và `token_loss`, so trên dev, mỗi cấu hình 2 đến 3 seed để tách nhiễu do seed.

## 6. Nếu train bằng verifier yếu

> Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận?

Cần lo khi khoảng cách giữa điểm chấm bằng verifier yếu và điểm chấm bằng C1 (score inflation) tăng dần, khi `format_rate` theo C1 giảm, hoặc khi completion đổi dạng bất thường như chứa nhiều số hay nhiều dòng nhãn (giống `NEW_EXPLOIT`).

Reward train chỉ đo những gì verifier thưởng. Trên hack bank, verifier yếu nhận nhầm 62,5% ca sai (`results/hacking.json`), nên reward có thể tăng mà model không giỏi hơn chút nào. Run của tôi train bằng C1, và score inflation trên held-out của DAPO bằng 0,0 ở cả hai họ. Muốn kết luận model tốt hơn thì phải chấm lại bằng verifier chặt trên dữ liệu model chưa thấy.

## 7. Khi nào chọn RLVR, SFT hay DPO

> Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22.

RLVR hợp với tác vụ có đáp án kiểm tra tự động được: tính tồn kho, đối soát số liệu, sinh SQL rồi so kết quả chạy, viết code có unit test. Tín hiệu là reward 0 hoặc 1 từ verifier. Bài lab này hợp với RLVR vì model gốc đã đúng khoảng 53%, nên có nhiều nhóm vừa có mẫu đúng vừa có mẫu sai để học.

SFT hợp khi có sẵn lời giải mẫu tốt nhưng không có verifier, hoặc khi cần dạy một format hay văn phong mới mà model gốc chưa biết. Tín hiệu là các cặp (prompt, lời giải mẫu).

DPO hợp khi chỉ so sánh được câu trả lời nào tốt hơn, không có một đáp án đúng duy nhất, ví dụ giọng văn khi trả lời khách hàng hay độ ngắn gọn. Tín hiệu là các cặp (chosen, rejected) do người hoặc model chấm.

## Khai báo dùng AI

Tôi dùng Claude Code (Claude Opus 5.5) để đọc đề, lập kế hoạch, viết code cho 8 tệp trong `rlvr/` và các negative case, trích số liệu từ log và kết quả, và viết nháp REPORT và REFLECTION. Tôi tự chạy notebook trên Colab để train và sinh completion.

Cách kiểm lại: chạy `python run.py check CP0` đến `CP5` (kèm `--with-own`), `python run.py test`, `check-run` và `trace` trên run thật, đối chiếu verifier C1 với nhãn của 60 dòng trong `data/hack_bank.jsonl`, và đọc lại từng hàm. Tôi chịu trách nhiệm giải thích được toàn bộ phần đã nộp.
