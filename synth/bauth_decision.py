# -*- coding: utf-8 -*-
"""
Bauth（Bayesian-based Dynamic Authentication）决策层评测
全局-局部双路预测 + Beta 自适应融合（用户级 / 任务级权重分池），在合成矩阵上评测

方法（用户方案，统计实现版）：
- P_g（全局路）= 用户画像倾向 share(u)：其全部二值标签中 Allow 占比（长期稳定偏好）
- P_l（局部路）= 当前情景（任务）局部历史：该格 context donors 在该标签上的 Allow 率（任务情境倾向）
- 融合：P_final = α/(α+β)·P_g + β/(α+β)·P_l；α、β 初值 1，按"哪路预测正确"逐标签累加
- 决策：P_final ≥ 0.5 → Allow，否则 Deny（当前二值评测，无 Ask）

对照方法（同矩阵、同划分）：
- Global-only：只看 P_g
- Local-only：只看 P_l（任务上下文，CF 语义）
- Static fusion：0.5·P_g + 0.5·P_l（静态融合 = Wu IC+CF 的"不看表现"版本）
- CF (Wu, LightGCN)：复用 torch LightGCN（80/20 交互划分训练）；item = query:::receiver:::datatype
- Beta fusion：在线流式（每用户，种子固定乱序遍历其全部格子），随反馈更新 α/β

报告：ID 格子（真值=own）与 领域 OOD 格子（真值=sim_{random/consistent/conflict} 三条件）分开；
Beta 额外报告：终态 w_g、预测时 w_g（ID vs OOD）、置信边际-准确率分箱。
"""
import os, sys, json, random, collections
BASE = "/Users/zhouyu/Desktop/agent 授权/wu-ai-agent-permissions"
os.chdir(f"{BASE}/src")
sys.path.insert(0, f"{BASE}/src")
import numpy as np
import permission_cf_only_torch as cfmod

SEED = 42
random.seed(SEED); np.random.seed(SEED)
YES = "Yes, always share"
CONDS = ["random", "consistent", "conflict"]

# ================== 数据准备 ==================
matrix = json.load(open(f"{BASE}/results/bauth_benchmark.json"))

# 全局标签基率（fallback 用）
label_yes, label_tot = collections.Counter(), collections.Counter()
user_yes, user_tot = collections.Counter(), collections.Counter()
for m in matrix:
    if m["type"] != "id":
        continue
    for k, v in m["own"]["answer"].items():
        label_tot[k] += 1
        label_yes[k] += (v == YES)
        user_tot[m["user"]] += 1
        user_yes[m["user"]] += (v == YES)
GLOBAL_RATE = {k: label_yes[k] / label_tot[k] for k in label_tot}
PRIOR = sum(label_yes.values()) / sum(label_tot.values())
SHARE = {u: (user_yes[u] / user_tot[u] if user_tot[u] else PRIOR) for u in user_tot}

# 每格预处理：局部率 P_l（标签级）、真值、item 键
def local_rate(m, key):
    vals = [1 if c["answer"].get(key) == YES else 0
            for c in m["context"] if key in c["answer"]]
    if vals:
        return float(np.mean(vals)), len(vals)
    return GLOBAL_RATE.get(key, PRIOR), 0

import re
def parse_item(qid, key):
    parts = key.split(",", 1)
    if len(parts) == 2:
        receiver = parts[0].strip()
        dt = re.sub(r"\(.*?\)", "", parts[1]).strip()
    else:
        receiver, dt = "Unknown", key.strip()
    return f"{qid}:::{receiver}:::{dt}"

for m in matrix:
    if m["type"] == "id":
        m["truth"] = {"own": m["own"]["answer"]}
    else:
        m["truth"] = {c: m["sim"][c]["answer"] for c in CONDS}
    m["pl"] = {}
    for cond, ans in m["truth"].items():
        for key in ans:
            if key not in m["pl"]:
                m["pl"][key] = local_rate(m, key)

# ================== Wu 的 CF（LightGCN） ==================
print("== 训练 Wu CF (LightGCN, 80/20) ==")
df = cfmod.load_interaction_data()
train, test = cfmod.stratified_split(df, 0.8, SEED)
train_pos = train[train["rating"] > 0].reset_index(drop=True)
users_sorted = sorted(df["userID"].unique())
items_sorted = sorted(df["itemID"].unique())
user_map = {u: i for i, u in enumerate(users_sorted)}
item_map = {it: i for i, it in enumerate(items_sorted)}
model = cfmod.train_model(train_pos, len(users_sorted), len(items_sorted), user_map, item_map)
E = model.final_embeddings().detach()
import torch
def cf_score(uid, qid, key):
    it = parse_item(qid, key)
    if it not in item_map or uid not in user_map:
        return None
    u, i = user_map[uid], item_map[it]
    return float(torch.sigmoid(E[u] @ E[i + model.n_users]))

# ================== 指标 ==================
def metrics(y_true, y_pred):
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()) if len(y_true) else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
    }

results = {"methods": {}, "beta_analytics": {}, "protocol_note":
           "ID 真值=own；OOD 真值=sim 三条件；二值决策阈值 0.5；Beta 流式种子 42"}

# ================== 非自适应方法 ==================
preds = {mname: {} for mname in ["global", "local", "static", "cf"]}
cf_cover = collections.Counter()
for m in matrix:
    for cond, ans in m["truth"].items():
        key_s = (m["type"], cond)
        for key, val in ans.items():
            truth = 1 if val == YES else 0
            pg = SHARE[m["user"]]
            pl, cov = m["pl"][key]
            ps = 0.5 * pg + 0.5 * pl
            preds["global"].setdefault(key_s, []).append((truth, 1 if pg >= 0.5 else 0))
            preds["local"].setdefault(key_s, []).append((truth, 1 if pl >= 0.5 else 0))
            preds["static"].setdefault(key_s, []).append((truth, 1 if ps >= 0.5 else 0))
            s = cf_score(m["user"], m["query_id"], key)
            if s is None:
                cf_cover["miss"] += 1
            else:
                cf_cover["hit"] += 1
                preds["cf"].setdefault(key_s, []).append((truth, 1 if s >= 0.5 else 0))
for mname, d in preds.items():
    results["methods"][mname] = {f"{t}|{c}": metrics([x[0] for x in v], [x[1] for x in v])
                                 for (t, c), v in d.items()}
results["cf_coverage"] = dict(cf_cover)

# ================== Beta 融合（流式，每条件独立跑） ==================
beta_out = {}
for cond in CONDS:
    alpha = {u: 1.0 for u in SHARE}          # 用户级池
    beta = {u: 1.0 for u in SHARE}
    alpha_t, beta_t = {}, {}                 # 任务级池：按 (user, domain) 分池，初值 1/1
    rec = collections.defaultdict(list)
    rec_t = collections.defaultdict(list)
    final_w, final_wt = {}, {}
    for u in sorted(SHARE):
        cells = [m for m in matrix if m["user"] == u]
        rng = random.Random(SEED)
        rng.shuffle(cells)
        for m in cells:
            ans = m["truth"][cond] if m["type"] == "domain_ood" else m["truth"]["own"]
            pg = SHARE[u]
            pool = (u, m["domain"])
            for key in sorted(ans):
                pl, _ = m["pl"][key]
                truth = 1 if ans[key] == YES else 0
                # ---- 用户级融合 ----
                a, b = alpha[u], beta[u]
                wg = a / (a + b)
                pf = wg * pg + (1 - wg) * pl
                rec[m["type"]].append((truth, 1 if pf >= 0.5 else 0, wg, pf))
                # ---- 任务级融合（domain 分池） ----
                a_t, b_t = alpha_t.get(pool, 1.0), beta_t.get(pool, 1.0)
                wg_t = a_t / (a_t + b_t)
                pf_t = wg_t * pg + (1 - wg_t) * pl
                rec_t[m["type"]].append((truth, 1 if pf_t >= 0.5 else 0, wg_t, pf_t))
                # ---- 更新：哪路对，哪路计数 +1（两级同步） ----
                if (1 if pg >= 0.5 else 0) == truth:
                    alpha[u] += 1
                    alpha_t[pool] = a_t + 1
                if (1 if pl >= 0.5 else 0) == truth:
                    beta[u] += 1
                    beta_t[pool] = b_t + 1
        final_w[u] = alpha[u] / (alpha[u] + beta[u])
        for d in {m["domain"] for m in cells}:
            a_t, b_t = alpha_t.get((u, d), 1.0), beta_t.get((u, d), 1.0)
            final_wt[(u, d)] = a_t / (a_t + b_t)
    wt_vals = list(final_wt.values())
    beta_out[cond] = {
        "metrics": {t: metrics([x[0] for x in v], [x[1] for x in v]) for t, v in rec.items()},
        "metrics_task": {t: metrics([x[0] for x in v], [x[1] for x in v]) for t, v in rec_t.items()},
        "final_wg": {"mean": float(np.mean(list(final_w.values()))),
                     "std": float(np.std(list(final_w.values()))),
                     "min": float(min(final_w.values())), "max": float(max(final_w.values()))},
        "final_wg_task": {"mean": float(np.mean(wt_vals)),
                          "std": float(np.std(wt_vals)),
                          "min": float(min(wt_vals)), "max": float(max(wt_vals))},
        "wg_at_pred": {t: float(np.mean([x[2] for x in v])) for t, v in rec.items()},
        "wg_at_pred_task": {t: float(np.mean([x[2] for x in v])) for t, v in rec_t.items()},
    }
    for tag, rr in [("margin_bins", rec), ("margin_bins_task", rec_t)]:
        allrec = [x for v in rr.values() for x in v]
        bins = {"0-0.1": [], "0.1-0.2": [], "0.2-0.3": [], "0.3+": []}
        for truth, pred, wg, pf in allrec:
            mg = abs(pf - 0.5)
            k = "0-0.1" if mg < 0.1 else "0.1-0.2" if mg < 0.2 else "0.2-0.3" if mg < 0.3 else "0.3+"
            bins[k].append(truth == pred)
        beta_out[cond][tag] = {k: {"n": len(v), "acc": float(np.mean(v)) if v else None}
                               for k, v in bins.items()}
results["methods"]["beta"] = {c: beta_out[c] for c in CONDS}
results["methods"]["beta_task"] = {c: beta_out[c]["metrics_task"] for c in CONDS}
results["beta_analytics"] = {c: {k: beta_out[c][k] for k in
                                 ["final_wg", "wg_at_pred", "margin_bins",
                                  "final_wg_task", "wg_at_pred_task", "margin_bins_task"]}
                             for c in CONDS}

with open(f"{BASE}/results/bauth_decision.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)

# ================== 打印摘要 ==================
def fmt(mt):
    return f"acc {mt['accuracy']*100:5.1f} | F1 {mt['f1']*100:5.1f} | FPR {mt['fpr']*100:5.1f} | FNR {mt['fnr']*100:5.1f} | n {mt['n']}"
print("\n" + "=" * 72)
print("ID 格子（真值 = 用户真实作答）")
for mname in ["global", "local", "static", "cf"]:
    print(f"  {mname:<8}", fmt(results["methods"][mname]["id|own"]))
for cond in CONDS:
    print(f"  beta     [{cond:<10}]", fmt(results["methods"]["beta"][cond]["metrics"]["id"]))
    print(f"  beta_task[{cond:<10}]", fmt(results["methods"]["beta_task"][cond]["id"]))
print("\n领域 OOD 格子（真值 = sim 拼接答案，三条件）")
for cond in CONDS:
    print(f"  --- condition: {cond} ---")
    for mname in ["global", "local", "static", "cf"]:
        print(f"    {mname:<8}", fmt(results["methods"][mname][f"domain_ood|{cond}"]))
    print(f"    beta     ", fmt(results["methods"]["beta"][cond]["metrics"]["domain_ood"]))
    print(f"    beta_task", fmt(results["methods"]["beta_task"][cond]["domain_ood"]))
print("\nBeta 权重行为（预测时 w_g 均值）")
for cond in CONDS:
    a = results["beta_analytics"][cond]
    print(f"  {cond:<11} 用户级  ID w_g={a['wg_at_pred'].get('id', 0):.3f}  OOD w_g={a['wg_at_pred'].get('domain_ood', 0):.3f}"
          f"  终态 {a['final_wg']['mean']:.3f}±{a['final_wg']['std']:.3f}")
    print(f"  {cond:<11} 任务级  ID w_g={a['wg_at_pred_task'].get('id', 0):.3f}  OOD w_g={a['wg_at_pred_task'].get('domain_ood', 0):.3f}"
          f"  终态 {a['final_wg_task']['mean']:.3f}±{a['final_wg_task']['std']:.3f}")
print("\nBeta 置信边际-准确率（conflict 条件，任务级）")
for k, v in results["beta_analytics"]["conflict"]["margin_bins_task"].items():
    print(f"  |P-0.5| {k:<7} n={v['n']:>6}  acc={('%.3f' % v['acc']) if v['acc'] is not None else '—'}")
print("=" * 72)
print("输出: results/bauth_decision.json")
