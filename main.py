import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
import networkx as nx


# ==========================================
# 1. 模拟数据生成 (无需修改)
# ==========================================
def generate_mock_data(num_users=100, num_items=50):
    # 生成社交关系 (User-User)
    social_graph = nx.watts_strogatz_graph(num_users, k=4, p=0.1)
    social_edge_index = torch.tensor(list(social_graph.edges)).t().contiguous()
    # 转换为无向图
    social_edge_index = torch.cat([social_edge_index, social_edge_index.flip(0)], dim=1)

    # 生成交互记录 (User-Item)
    interactions = []
    for u in range(num_users):
        # 模拟每个用户随机交互 3-10 个物品
        num_inter = np.random.randint(3, 10)
        items = np.random.choice(num_items, num_inter, replace=False)
        for i in items:
            interactions.append([u, i])

    inter_edge_index = torch.tensor(interactions).t().contiguous()
    return social_edge_index, inter_edge_index


# ==========================================
# 2. 核心模型: LightGCN 卷积层 (已修正 Bug)
# ==========================================
class SimpleLightGCN(MessagePassing):
    def __init__(self):
        super().__init__(aggr='add')

    def forward(self, x, edge_index):
        # x 是 (source_features, target_features) 的元组
        # edge_index 是 source -> target 的边
        row, col = edge_index

        # [Fix]: 处理元组类型的输入，获取目标节点数量
        if isinstance(x, tuple):
            num_nodes = x[1].size(0)
        else:
            num_nodes = x.size(0)

        # 计算归一化系数 (LightGCN 核心: 1/sqrt(deg_u * deg_i))
        deg = degree(col, num_nodes, dtype=x[0].dtype if isinstance(x, tuple) else x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 开始消息传递
        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        # 消息传递：邻居特征 * 归一化系数
        return norm.view(-1, 1) * x_j


# ==========================================
# 3. 核心模型: Social-GAT 主类 (无需修改)
# ==========================================
class SocialGAT(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super(SocialGAT, self).__init__()

        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)

        # 初始化
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        # 社交编码器 (GAT)
        self.social_gat = GATConv(embed_dim, embed_dim, heads=1, concat=False)

        # 交互编码器 (LightGCN)
        self.interaction_conv = SimpleLightGCN()

        # 门控融合层
        self.gate_layer = nn.Linear(embed_dim * 2, embed_dim)

        # 预测层
        self.mlp_predict = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.last_att_weights = None

    def forward(self, social_edge_index, inter_edge_index):
        u_emb = self.user_embedding.weight
        i_emb = self.item_embedding.weight

        # 1. Social Encoder
        # return_attention_weights 返回 (output, (edge_index, alpha))
        h_social, att_tuple = self.social_gat(u_emb, social_edge_index, return_attention_weights=True)
        self.last_att_weights = att_tuple  # 保存用于分析

        # 2. Interaction Encoder
        # 翻转边方向：从 Item 聚合到 User
        h_inter = self.interaction_conv((i_emb, u_emb), inter_edge_index.flip(0))

        # 3. Gating Fusion
        combined = torch.cat([h_social, h_inter], dim=1)
        g = torch.sigmoid(self.gate_layer(combined))

        z_u = g * h_social + (1 - g) * h_inter

        return z_u, i_emb, g

    def predict(self, user_indices, item_indices, z_u, i_emb):
        users_final = z_u[user_indices]
        items_final = i_emb[item_indices]
        cat_input = torch.cat([users_final, items_final], dim=1)
        return self.mlp_predict(cat_input).squeeze()


# ==========================================
# 4. 运行主流程
# ==========================================
if __name__ == "__main__":
    # 参数配置
    NUM_USERS = 200
    NUM_ITEMS = 100
    EMBED_DIM = 32
    LR = 0.01
    EPOCHS = 30  # 演示用，设小一点

    # 生成数据
    print(">>> [1/4] 正在生成模拟数据...")
    social_idx, inter_idx = generate_mock_data(NUM_USERS, NUM_ITEMS)
    print(f"    - 社交网络边数: {social_idx.shape[1]}")
    print(f"    - 交互网络边数: {inter_idx.shape[1]}")

    # 初始化
    model = SocialGAT(NUM_USERS, NUM_ITEMS, EMBED_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    # 训练
    print("\n>>> [2/4] 开始训练模型...")
    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        # Forward
        user_final, item_final, _ = model(social_idx, inter_idx)

        # 构造简单的训练样本 (利用现有的交互边作为正样本)
        batch_users = inter_idx[0]
        batch_items = inter_idx[1]
        labels = torch.ones(batch_users.shape[0])  # 假设正样本分为 1

        preds = model.predict(batch_users, batch_items, user_final, item_final)
        loss = criterion(preds, labels)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch + 1:02d}/{EPOCHS} | Loss: {loss.item():.4f}")

    # 分析
    print("\n>>> [3/4] 模型验证与解释...")
    model.eval()
    with torch.no_grad():
        z_u, i_emb, gates = model(social_idx, inter_idx)

        # 门控分析
        avg_g = gates.mean().item()
        print(f"    - 平均门控系数 g = {avg_g:.4f}")
        print(f"    - 解释: 模型认为用户的决策 {'更依赖社交' if avg_g > 0.5 else '更依赖个人偏好'}")

        # 安全性分析接口
        if model.last_att_weights is not None:
            print("    - [安全性] Attention 权重已捕获，可用于检测异常邻居权重分布。")

    # 推荐演示
    print("\n>>> [4/4] 在线推荐演示 (User ID: 0)...")
    target_user = 0
    all_items = torch.arange(NUM_ITEMS)
    # 预测该用户对所有 100 个物品的评分
    user_vec = torch.tensor([target_user] * NUM_ITEMS)
    with torch.no_grad():
        scores = model.predict(user_vec, all_items, z_u, i_emb)

    # 取 Top 3
    vals, inds = torch.topk(scores, k=3)
    for i in range(3):
        print(f"    推荐 {i + 1}: 物品 ID {inds[i].item()} (预测分: {vals[i].item():.2f})")