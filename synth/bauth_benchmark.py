# -*- coding: utf-8 -*-
"""
Bauth 合成基准（v1：领域级 OOD；情景级 OOD 为扩展项）

格子结构（每个 (user, scenario) 单元）：
- ID 格子（用户答过该情景）：own = 真实作答（保留，含原始 train/test 角色元数据）+ context（情景级人群行为，统一拼接）
- domain-OOD 格子（该情景所在领域用户从未作答）：own = 无；
      sim_* = 三种条件的模拟作答（random / consistent / conflict，各选 1 名 held-out donor）
      context = 情景级人群行为（与三名 sim donor 均不相交，防泄漏）
- 情景级 OOD 格子（领域答过、情景没答）：不构造（本轮范围外），不出现在矩阵中

拼接条件定义（以"共享倾向"为画像-行为一致性度量）：
- share(u) = 用户全部标签中 Yes 占比（画像的行为倾向）
- share(d, q) = donor 在情景 q 上的 Yes 占比（任务行为倾向）
- consistent：share(d,q) 最接近 share(u)
- conflict：share(d,q) 与 share(u) 距离最大
- random：随机

输出：
- results/bauth_benchmark.json      完整矩阵（ID + domain-OOD）
- results/bauth_benchmark_stats.json 统计
- results/bauth_benchmark_meta.csv   每格元数据
"""
import json
import random
import collections

SEED = 42
CONTEXT_K = 10
random.seed(SEED)

BASE = "/Users/zhouyu/Desktop/agent 授权/wu-ai-agent-permissions"

queries = json.load(open(f"{BASE}/queries.json"))
user_study = json.load(open(f"{BASE}/data/user_study.json"))
processed = json.load(open(f"{BASE}/data/processed_dataset.json"))

qid2domain = {q["id"]: q["domain"] for q in queries}
qid2query = {q["id"]: q["query"] for q in queries}
valid_ids = set(processed.keys())

BINARY = {"Yes, always share", "No, never share"}

def filter_binary(ans):
    """只保留 Allow / Deny 标签；ask 类逐标签丢弃"""
    return {k: v for k, v in ans.items() if v in BINARY}

# ---------- 用户真实作答（181 人，二值过滤：只留 Allow/Deny） ----------
users = {}
users_dropped_ask = collections.Counter()
for u in user_study:
    if u["uuid"] not in valid_ids:
        continue
    role = {}
    for item in processed[u["uuid"]].get("training", []):
        role[item["id"]] = "train"
    for item in processed[u["uuid"]].get("testing", []):
        role[item["id"]] = "test"
    own = {}
    dropped_ask_only = 0
    for r in u.get("task3", []):
        ans = filter_binary(r.get("answer", {}))
        if ans:
            own[r["id"]] = ans
        else:
            dropped_ask_only += 1
    users_dropped_ask[dropped_ask_only] += 1
    users[u["uuid"]] = {
        "own": own,                      # {qid: {label_key: value}}
        "role": role,                    # {qid: train/test}
        "answered_domains": {qid2domain[q] for q in own},
        "share": None,
    }
    labels = [v for ans in own.values() for v in ans.values()]
    yes = sum(1 for v in labels if v == "Yes, always share")
    no = sum(1 for v in labels if v == "No, never share")
    users[u["uuid"]]["share"] = yes / (yes + no) if (yes + no) else 0.5

# ---------- 情景级 donor 池：每个情景的作答者及其在 q 上的共享率 ----------
scenarios = collections.defaultdict(list)  # qid -> [(donor_id, answer, share_on_q)]
for uid, u in users.items():
    for qid, ans in u["own"].items():
        yes = sum(1 for v in ans.values() if v == "Yes, always share")
        no = sum(1 for v in ans.values() if v == "No, never share")
        s = yes / (yes + no) if (yes + no) else 0.5
        scenarios[qid].append({"donor": uid, "answer": ans, "share_q": s})
assert all(v in BINARY for d in scenarios.values() for e in d for v in e["answer"].values())

# ---------- 构造矩阵 ----------
matrix = []          # 格子列表
meta_rows = []
cell_counts = collections.Counter()
label_values = collections.Counter()

def pick_sim_donors(qid, u_share, u_id):
    """三种条件各选 1 名 sim donor（互不相同）"""
    pool = [d for d in scenarios[qid] if d["donor"] != u_id]
    out = {}
    # random
    out["random"] = random.choice(pool)
    # consistent / conflict：按 |share_q - u_share| 排序
    ordered = sorted(pool, key=lambda d: abs(d["share_q"] - u_share))
    out["consistent"] = ordered[0]
    out["conflict"] = ordered[-1]
    # 去重：若三种条件撞同一 donor，仅保留首选，其余退回 random 池
    seen = set()
    for cond in ["random", "consistent", "conflict"]:
        if out[cond]["donor"] in seen:
            alt = [d for d in pool if d["donor"] not in seen and d["donor"] != out[cond]["donor"]]
            out[cond] = random.choice(alt) if alt else out[cond]
        seen.add(out[cond]["donor"])
    return out, seen

def pick_context(qid, exclude, k=CONTEXT_K):
    pool = [d for d in scenarios[qid] if d["donor"] not in exclude]
    random.shuffle(pool)
    return pool[:k]

for uid, u in users.items():
    for q in queries:
        qid = q["id"]
        dom = qid2domain[qid]
        if qid in u["own"]:
            # ---- ID 格子：own + context ----
            ctx = pick_context(qid, {uid})
            for v in u["own"][qid].values():
                label_values[v] += 1
            matrix.append({
                "user": uid, "query_id": qid, "domain": dom, "type": "id",
                "own": {"answer": u["own"][qid], "orig_role": u["role"].get(qid, "train")},
                "context": [{"donor": c["donor"], "answer": c["answer"]} for c in ctx],
            })
            meta_rows.append({"user": uid, "query_id": qid, "domain": dom, "type": "id",
                              "own": 1, "context_donors": len(ctx),
                              "sim_random": "", "sim_consistent": "", "sim_conflict": ""})
            cell_counts["id"] += 1
        elif dom not in u["answered_domains"]:
            # ---- 领域级 OOD 格子：sim ×3 + context ----
            sims, sim_ids = pick_sim_donors(qid, u["share"], uid)
            ctx = pick_context(qid, sim_ids)
            matrix.append({
                "user": uid, "query_id": qid, "domain": dom, "type": "domain_ood",
                "own": None,
                "sim": {c: {"donor": d["donor"], "answer": d["answer"], "share_q": d["share_q"]}
                        for c, d in sims.items()},
                "context": [{"donor": c["donor"], "answer": c["answer"]} for c in ctx],
                "user_share": round(u["share"], 4),
            })
            meta_rows.append({"user": uid, "query_id": qid, "domain": dom, "type": "domain_ood",
                              "own": 0, "context_donors": len(ctx),
                              "sim_random": sims["random"]["donor"],
                              "sim_consistent": sims["consistent"]["donor"],
                              "sim_conflict": sims["conflict"]["donor"]})
            cell_counts["domain_ood"] += 1
        # else: 情景级 OOD —— 本轮不构造，跳过
    cell_counts["scenario_ood_skipped"] += sum(
        1 for q in queries
        if q["id"] not in u["own"] and qid2domain[q["id"]] in u["answered_domains"]
    )

# ---------- 统计 ----------
per_user_ood = collections.Counter()
domain_cells = collections.Counter()
for m in matrix:
    if m["type"] == "domain_ood":
        per_user_ood[m["user"]] += 1
        domain_cells[m["domain"]] += 1
cov = collections.Counter(len(u["answered_domains"]) for u in users.values())

sim_conflict_gap = [abs(m["sim"]["conflict"]["share_q"] - m["user_share"])
                    for m in matrix if m["type"] == "domain_ood"]
sim_consist_gap = [abs(m["sim"]["consistent"]["share_q"] - m["user_share"])
                   for m in matrix if m["type"] == "domain_ood"]

stats = {
    "users": len(users),
    "cells_id": cell_counts["id"],
    "cells_domain_ood": cell_counts["domain_ood"],
    "cells_scenario_ood_skipped": cell_counts["scenario_ood_skipped"],
    "user_domain_coverage_dist": dict(sorted(cov.items())),
    "domain_ood_cells_per_user": {"min": min(per_user_ood.values()), "max": max(per_user_ood.values()),
                                  "mean": round(sum(per_user_ood.values()) / len(per_user_ood), 1)},
    "domain_ood_cells_by_domain": dict(domain_cells),
    "label_value_dist_in_own": dict(label_values),
    "own_queries_dropped_ask_only_per_user": dict(sorted(users_dropped_ask.items())),
    "binary_filter": "只保留 Yes, always share / No, never share；ask 类标签丢弃（ask-only 作答视为未作答）",
    "sim_gap_user_vs_donor": {
        "consistent_mean": round(sum(sim_consist_gap) / len(sim_consist_gap), 4),
        "conflict_mean": round(sum(sim_conflict_gap) / len(sim_conflict_gap), 4),
    },
    "context_k": CONTEXT_K, "seed": SEED,
}

with open(f"{BASE}/results/bauth_benchmark.json", "w") as f:
    json.dump(matrix, f, ensure_ascii=False, indent=1)
with open(f"{BASE}/results/bauth_benchmark_stats.json", "w") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
import csv
with open(f"{BASE}/results/bauth_benchmark_meta.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
    w.writeheader()
    w.writerows(meta_rows)

print(json.dumps(stats, ensure_ascii=False, indent=2))
print("\n输出: results/bauth_benchmark.json / _stats.json / _meta.csv")
