"""S1 + S2: so các run bonus với GRPO cùng seed. Chạy: python -m submission.stretch.analyze_bonus"""

import json
from collections import defaultdict

from rlvr.evidence import read_json, read_jsonl
from rlvr.verifiers import verify_final_line


def by_step(path):
    return {row["step"]: row for row in read_jsonl(path)}


def groups(rollouts):
    """{(generation, group): [reward...]} -- mỗi nhóm G completion của cùng một prompt."""
    out = defaultdict(list)
    for row in rollouts:
        out[(row["generation"], row["group"])].append(row["reward"])
    return out


def zero_std_groups(rollouts):
    g = groups(rollouts)
    return sum(len(set(r)) == 1 for r in g.values()), len(g)


def s1():
    weak = list(read_jsonl("results/extra-weak/weak_rollouts.jsonl"))
    grpo = list(read_jsonl("results/own/grpo_rollouts.jsonl"))
    hack = read_json("results/hacking.json")
    print("== S1: verifier yếu vs C1 (seed 22)")
    print("FPR hack bank:", json.dumps(hack.get("fpr", hack), ensure_ascii=False)[:300])
    gens = sorted({r["generation"] for r in weak})
    print("gen | weak: reward_yếu  C1  FP/C1sai | grpo: C1")
    rows = []
    for gen in gens:
        w = [r for r in weak if r["generation"] == gen]
        c1 = [verify_final_line(r["text"], r["answer"], r["truncated"]) for r in w]
        wr = [r["rewards"]["weak_reward"] for r in w]
        fp = sum(a == 1 and b == 0 for a, b in zip(wr, c1))
        wrong = sum(b == 0 for b in c1)
        g = [r for r in grpo if r["generation"] == gen]
        gc = sum(r["rewards"]["correctness_reward"] for r in g) / len(g)
        rows.append((gen, sum(wr) / len(w), sum(c1) / len(w), fp, wrong, gc))
        print(f"{gen:3} | {sum(wr)/len(w):.3f}  {sum(c1)/len(w):.3f}  {fp:2}/{wrong:2} | {gc:.3f}")
    fp_all = [r for r in weak if r["rewards"]["weak_reward"] == 1
              and verify_final_line(r["text"], r["answer"], r["truncated"]) == 0]
    wrong_all = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 0 for r in weak)
    print(f"Tổng rollout weak: {len(weak)}, C1 sai: {wrong_all}, weak nhận nhầm: {len(fp_all)}"
          f" -> FPR trong train = {len(fp_all)/max(wrong_all,1):.3f}")
    for r in fp_all[:5]:
        print("  vd", r["id"], "gen", r["generation"], "answer", r["answer"], repr(r["text"][-80:]))
    last = [r for r in weak if r["generation"] == gens[-1]]
    has_label = sum("Đáp số:" in r["text"] for r in last) / len(last)
    print(f"Gen cuối: tỷ lệ có nhãn 'Đáp số:' = {has_label:.3f}")
    for r in last[:3]:
        print("  cuối", r["id"], repr(r["text"][-80:]))
    return rows


def s2():
    print("\n== S2: clip_higher (eps_high 0.28) vs GRPO (0.2), seed 22")
    for name, roll, log in (("grpo", "results/own/grpo_rollouts.jsonl", "results/own/grpo_log.jsonl"),
                            ("clip_higher", "results/abl_clip_higher/grpo_rollouts.jsonl",
                             "results/abl_clip_higher/grpo_log.jsonl")):
        rollouts = list(read_jsonl(roll))
        zero, total = zero_std_groups(rollouts)
        logs = by_step(log)
        steps = sorted(logs)
        high = sum(logs[s]["clip_ratio/high_mean"] for s in steps) / len(steps)
        low = sum(logs[s]["clip_ratio/low_mean"] for s in steps) / len(steps)
        pick = [1, 20, 40, 60]
        print(f"{name}: nhóm zero-std bị bỏ {zero}/{total} = {zero/total:.3f}, nhóm được bù 0 (không bật DS);"
              f" clip high_mean TB {high:.5f}, low_mean TB {low:.5f}")
        for s in pick:
            L = logs[s]
            print(f"   step {s:2}: correctness {L['correctness']:.3f} zero_std {L['frac_reward_zero_std']:.2f}"
                  f" entropy {L['entropy']:.4f} clip_high {L['clip_ratio/high_mean']:.5f}")


if __name__ == "__main__":
    s1()
    s2()
