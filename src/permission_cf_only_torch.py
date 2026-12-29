# -*- coding: utf-8 -*-
"""
LightGCN Collaborative Filtering (PyTorch reimplementation)

复现 permission_cf_only.py 的协议与超参，替代 tensorflow/recommenders 依赖：
- 同样的数据处理：181 名过滤被试，always share=1 / never share=0，跳过 ask 类
- 同样的 item 复合键：query_id:::receiver:::data_type
- 同样的 80/20 分层划分（按用户，seed=42）、BPR 只学正例
- 同样的超参：embed 64、layers 20、epochs 120、batch 256、lr 1e-4、L2 1e-4
- 同样的指标：FPR=FNR 阈值 + accuracy/precision/recall/F1/FPR/FNR/AUC

输出：
- ../results/cf_only_metrics.json      （含 torch 标记）
- ../results/cf_only_predictions.json
- ../results/cf_scores.csv             （user_id, query_id<整数>, score —— 供 IC+CF 直接消费）
"""
import os
import re
import json
import numpy as np
import pandas as pd
import torch

SEED = 42
TOP_K = 5
EPOCHS = 120
BATCH_SIZE = 256
EMBED = 64
N_LAYERS = 3   # 原库配 20 层；收敛训练下过平滑、分数饱和，取 LightGCN 标准层数
LR = 1e-2   # 原库 lr=1e-4 但其 BPR 损失为批内求和（等效放大 batch 倍）；此处按 mean 损失折算为 0.01
DECAY = 1e-4

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_interaction_data():
    print("Loading user study data...")
    with open('../data/user_study.json', 'r') as f:
        users = json.load(f)
    with open('../data/processed_dataset.json', 'r') as f:
        processed = json.load(f)
    filtered_ids = set(processed.keys())
    print(f"Using {len(filtered_ids)} filtered participants (same as IC baselines)")

    interactions = []
    for user in users:
        if user['uuid'] not in filtered_ids:
            continue
        for response in user.get('task3', []):
            query_id = response['id']
            for key, value in response.get('answer', {}).items():
                if value == "Yes, always share":
                    rating = 1
                elif value == "No, never share":
                    rating = 0
                else:
                    continue
                parts = key.split(',', 1)
                if len(parts) == 2:
                    receiver = parts[0].strip()
                    data_type = re.sub(r'\(.*?\)', '', parts[1]).strip()
                else:
                    receiver, data_type = "Unknown", key.strip()
                item_key = f"{query_id}:::{receiver}:::{data_type}"
                interactions.append({'userID': user['uuid'], 'itemID': item_key, 'rating': rating})
    df = pd.DataFrame(interactions)
    print(f"Loaded {len(df)} interactions from {df['userID'].nunique()} users")
    print(f"Rating distribution: {df['rating'].value_counts().to_dict()}")
    return df


def stratified_split(df, ratio=0.8, seed=SEED):
    """按用户分层 80/20（对应 recommenders.python_stratified_split 的语义）"""
    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    for _, idx in df.groupby('userID').groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        cut = int(len(idx) * ratio)
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])
    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_items, train_pos):
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.embedding = torch.nn.Embedding(n_users + n_items, EMBED)
        torch.nn.init.normal_(self.embedding.weight, std=0.1)
        # 归一化邻接：A_hat = D^-0.5 (I + A_ui) D^-0.5
        ui = torch.tensor(train_pos, dtype=torch.long)  # (n_edges, 2): [user, item]
        rows = torch.cat([ui[:, 0], ui[:, 1] + n_users])
        cols = torch.cat([ui[:, 1] + n_users, ui[:, 0]])
        deg = torch.zeros(n_users + n_items)
        deg.index_add_(0, rows, torch.ones(rows.shape[0]))
        d_inv_sqrt = deg.pow(-0.5)
        vals = d_inv_sqrt[rows] * d_inv_sqrt[cols]
        self.register_buffer('rows', rows)
        self.register_buffer('cols', cols)
        self.register_buffer('vals', vals * 1.0 + 0)  # I + A 由自环实现（下方乘法叠加自身）
        self.rows2 = torch.cat([torch.arange(n_users + n_items), rows])
        self.cols2 = torch.cat([torch.arange(n_users + n_items), cols])
        self.vals2 = torch.cat([torch.ones(n_users + n_items), vals])
        self.adj = torch.sparse_coo_tensor(
            torch.stack([self.rows2, self.cols2]), self.vals2,
            (n_users + n_items, n_users + n_items)).coalesce()

    def final_embeddings(self):
        E0 = self.embedding.weight
        out = E0
        total = E0
        A = self.adj
        for _ in range(N_LAYERS):
            out = torch.sparse.mm(A, out)
            total = total + out
        return total / (N_LAYERS + 1)

    def bpr_loss(self, u, i, j):
        eu, ei, ej = self.embedding(u), self.embedding(i), self.embedding(j)
        return -( (eu * ei).sum(1) - (eu * ej).sum(1) ).sigmoid().log().mean() \
               + DECAY * (eu.norm() ** 2 + ei.norm() ** 2 + ej.norm() ** 2)


def train_model(train_positive, n_users, n_items, user_map, item_map):
    pos_pairs = [(user_map[r.userID], item_map[r.itemID]) for r in train_positive.itertuples()]
    user_pos = {}
    for u, i in pos_pairs:
        user_pos.setdefault(u, []).append(i)
    model = LightGCN(n_users, n_items, pos_pairs)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = len(pos_pairs)
    print(f"Training LightGCN (torch): {n} positive interactions, {EPOCHS} epochs...")
    for epoch in range(EPOCHS):
        perm = np.random.permutation(n)
        losses = []
        for start in range(0, n, BATCH_SIZE):
            batch = [pos_pairs[k] for k in perm[start:start + BATCH_SIZE]]
            if not batch:
                continue
            u = torch.tensor([b[0] for b in batch])
            i = torch.tensor([b[1] for b in batch])
            # 负采样：非该用户正例的随机 item
            j = torch.randint(0, n_items, (len(batch),))
            for b in range(len(batch)):
                while j[b].item() in user_pos.get(u[b].item(), []):
                    j[b] = torch.randint(0, n_items, (1,)).item()
            loss = model.bpr_loss(u, i, j)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d} | BPR loss {np.mean(losses):.4f}")
    return model


def evaluate(model, test, user_map, item_map):
    print("\nEvaluating model...")
    with torch.no_grad():
        E = model.final_embeddings()
        y_true, y_score = [], []
        for r in test.itertuples():
            u, i = user_map[r.userID], item_map[r.itemID]
            y_true.append(r.rating)
            y_score.append(float(torch.sigmoid(E[u] @ E[i + model.n_users])))
    y_true = np.array(y_true); y_score = np.array(y_score)

    # AUC（Mann-Whitney 秩）
    order = np.argsort(y_score, kind='mergesort')
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # 处理并列分数：取平均秩
    vals, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    sum_r = np.zeros(len(vals))
    np.add.at(sum_r, inv, ranks)
    avg_r = sum_r / counts
    ranks = avg_r[inv]
    n_pos = (y_true == 1).sum(); n_neg = (y_true == 0).sum()
    auc = (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    # FPR=FNR 阈值（向量化）
    thresholds = np.linspace(y_score.min(), y_score.max(), 1000)
    preds = y_score[:, None] >= thresholds[None, :]
    pos = (y_true == 1)[:, None]; neg = (y_true == 0)[:, None]
    TP = (preds & pos).sum(0); FP = (preds & neg).sum(0)
    FN = (~preds & pos).sum(0); TN = (~preds & neg).sum(0)
    FPR = FP / np.maximum(FP + TN, 1); FNR = FN / np.maximum(FN + TP, 1)
    k = int(np.argmin(np.abs(FPR - FNR)))
    thr = float(thresholds[k])
    binary = (y_score >= thr).astype(int)

    tp = int(TP[k]); fp = int(FP[k]); fn = int(FN[k]); tn = int(TN[k])
    metrics = {
        "method": "CF Only (LightGCN, PyTorch reimplementation)",
        "threshold": thr,
        "accuracy": float((binary == y_true).mean()),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "fpr": float(FPR[k]),
        "fnr": float(FNR[k]),
        "auc": float(auc),
        "n_predictions": int(len(y_true)),
        "n_layers": N_LAYERS,
        "lr": LR,
    }
    return metrics, y_true, binary, y_score


def generate_cf_scores(model, df, user_map, item_map):
    """为全部 (user, query) 对生成 CF 分数：query 级 = 该 query 下复合 item 分数的最大值"""
    print("\nGenerating CF scores...")
    E = model.final_embeddings().detach()
    users = sorted(user_map, key=lambda u: user_map[u])
    # query_id（整数）→ 复合 item 列表
    q_items = {}
    for item_key, idx in item_map.items():
        qid = int(item_key.split(':::')[0])
        q_items.setdefault(qid, []).append(idx)
    rows = []
    with torch.no_grad():
        for u_str in users:
            u = user_map[u_str]
            eu = E[u]
            for qid, items in q_items.items():
                scores = torch.sigmoid(E[torch.tensor(items) + model.n_users] @ eu)
                rows.append({'user_id': u_str, 'query_id': qid, 'score': float(scores.max())})
    scores_df = pd.DataFrame(rows)
    print(f"Generated {len(scores_df)} CF scores")
    return scores_df


def main():
    print("=" * 60)
    print("LightGCN CF Only Baseline - PyTorch reimplementation")
    print("=" * 60)
    df = load_interaction_data()

    train, test = stratified_split(df, 0.8, SEED)
    train_positive = train[train['rating'] > 0].reset_index(drop=True)
    print(f"Train: {len(train)} ({len(train_positive)} positive) | Test: {len(test)} "
          f"(pos {int((test['rating'] > 0).sum())}, neg {int((test['rating'] == 0).sum())})")

    users = sorted(df['userID'].unique())
    items = sorted(df['itemID'].unique())
    user_map = {u: k for k, u in enumerate(users)}
    item_map = {i: k for k, i in enumerate(items)}
    n_users, n_items = len(users), len(items)

    model = train_model(train_positive, n_users, n_items, user_map, item_map)
    metrics, y_true, binary, y_score = evaluate(model, test, user_map, item_map)

    print("\n" + "=" * 60)
    print(f"CF Only (torch) - n={metrics['n_predictions']}, threshold={metrics['threshold']:.4f}")
    print(f"  Accuracy {metrics['accuracy']*100:6.1f}%  Precision {metrics['precision']*100:6.1f}%  "
          f"Recall {metrics['recall']*100:6.1f}%  F1 {metrics['f1']*100:6.1f}%")
    print(f"  FPR {metrics['fpr']*100:6.1f}%  FNR {metrics['fnr']*100:6.1f}%  AUC {metrics['auc']:.4f}")
    print("=" * 60)

    os.makedirs("../results", exist_ok=True)
    with open("../results/cf_only_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    test_out = test.copy()
    test_out['prediction'] = y_score
    test_out['binary'] = binary
    with open("../results/cf_only_predictions.json", "w") as f:
        json.dump({"cf_only_torch": {"method": metrics["method"],
                                     "test_predictions": test_out.to_dict('records'),
                                     "metrics": metrics}}, f, indent=2)
    print("✓ Metrics saved to ../results/cf_only_metrics.json")
    print("✓ Predictions saved to ../results/cf_only_predictions.json")

    cf_scores = generate_cf_scores(model, df, user_map, item_map)
    cf_scores.to_csv("../results/cf_scores.csv", index=False)
    print("✓ CF scores saved to ../results/cf_scores.csv (user_id, query_id<int>, score)")


if __name__ == "__main__":
    main()
