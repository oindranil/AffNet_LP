"""
program: utilities needed by affinity matrix computation script
author: indranil ojha

"""
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.random import set_seed as tf_seed
from torch_geometric.utils import remove_isolated_nodes, homophily 
from torch_geometric.utils import negative_sampling
from numpy.random import seed as np_seed
from random import seed as random_seed
from sklearn.metrics import roc_auc_score
from ogb.linkproppred import Evaluator
from load import tf_edge_index_to_torch
import torch
import numpy as np
import os

# parse command line arguments
def parse_arg(root):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--emb_features', type=int)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--max_nodes', type=int, default=13)
    parser.add_argument('--init_lr', type=float)
    parser.add_argument('--epochs', type=int)

    args = parser.parse_args()
    
    dataset_name = args.dataset
    emb_features = args.emb_features
    n_heads = args.n_heads
    max_nodes = args.max_nodes
    init_lr = args.init_lr
    epochs = args.epochs

    return(dataset_name, emb_features, n_heads, max_nodes, init_lr, epochs)

# read saved parameters for dataset
def get_params(dataset_name, root):
    params_fname = f"{root}params/params.csv"
    params_df = pd.read_csv(params_fname)
    params_df = params_df[params_df['dataset']==dataset_name]
    params_df = params_df[['emb_features', 'n_heads', 'max_nodes', 'pca_preserve', 'init_lr', 'epochs']]
    emb_features, n_heads, max_nodes, pca_preserve, init_lr, epochs = params_df.iloc[0].values
    emb_features = int(emb_features)
    n_heads = int(n_heads)
    max_nodes = int(max_nodes)
    epochs = int(epochs)
    return(emb_features, n_heads, max_nodes, init_lr, epochs)

# set all seeds for reproducibility
def set_seeds(seed=13):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random_seed(seed)
    tf_seed(seed)
    np_seed(seed)

    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device == 'cuda:0':
      torch.cuda.manual_seed(seed)
      torch.cuda.manual_seed_all(seed)
      torch.backends.cudnn.deterministic = True
      torch.backends.cudnn.benchmark = False
    
# retrieve homophily for dataset
def get_edge_h(dataset_name, root):
    edge_h_fname = f"{root}params/edge_h.csv"
    edge_h_df = pd.read_csv(edge_h_fname)
    edge_h_df = edge_h_df[edge_h_df['dataset']==dataset_name]
    edge_h_df = edge_h_df['edge_h']
    return(edge_h_df.iloc[0])

# compute node level edge homophily
def get_node_h(adj, y):
    eps = 1e-8
    n_nodes = len(y)
    y_np = y.numpy()
    # adj can be sparse or dense
    if isinstance(adj, tf.Tensor): # dense
        adj_np = adj.numpy()
    else: # sparse
        adj_np = tf.sparse.to_dense(adj).numpy()
    yy = np.tile(y_np, (n_nodes,1))
    yy_t = np.transpose(yy)
    match = (yy==yy_t).astype(int) 
    match = np.multiply(adj_np, match)
    nodewise_match = np.sum(match, axis=1)
    degree = np.sum(adj_np, axis=1)
    node_h = np.divide(nodewise_match+eps, degree+eps)
    return(node_h)    

def get_self_affinity(aff_matrix):
    n_nodes = aff_matrix.shape[0]
    diag = tf.linalg.diag_part(aff_matrix).numpy()
    all_sum = tf.reduce_sum(aff_matrix).numpy()
    diag_sum = tf.reduce_sum(diag).numpy()
    non_diag_sum = all_sum - diag_sum
    non_diag_mean = non_diag_sum/(n_nodes * (n_nodes - 1))
    self_affinity = diag / non_diag_mean
    return(self_affinity)

def get_degree_1D(edge_index, n_nodes):
    deg = np.zeros(n_nodes)
    for i in range(n_nodes):
        deg[i] = np.sum(edge_index.numpy()[0,:]==i)
    return(deg)

def count_isolated_nodes_pyg(sg):
    num_nodes = sg.num_nodes
    edge_index = sg.edge_index

    connected = torch.zeros(num_nodes, dtype=torch.bool)
    connected[edge_index[0]] = True
    connected[edge_index[1]] = True

    num_isolated = (~connected).sum().item()
    return num_isolated

def remove_isolated(data):
    n_nodes_before =data.x.shape[0]
    _, _, mask = remove_isolated_nodes(data.edge_index, num_nodes=n_nodes_before)
    data = data.subgraph(mask)
    n_nodes_after =data.x.shape[0]
    nodes_removed = n_nodes_before - n_nodes_after
    return(data, nodes_removed)

def get_homophily(data):
    h = homophily(data.edge_index, data.y, method='edge')
    return(h)

def bin_it(a, n_bins=5):
    min_a, max_a = np.min(a), np.max(a)
    width = (max_a-min_a)/n_bins
    b = np.floor(((a-min_a)/width))
    return(b)

def plot_hist(losses, dataset_name, results_folder, ylabel, plot_flag=True, save_flag=False):
    epochs = len(losses[0])
    title = dataset_name
    legends = ["single-headed w/o sep", "multi-headed w/o sep", 
               "single-headed with sep", "multi-headed with sep"]
    linestyles = ['dotted', 'dashed','solid', 'solid' ]
    linewidths = [2, 2, 2, 3]
    plt.figure(figsize=(6,6), dpi=600)
    for i, loss in enumerate(losses):
        plt.plot(loss, label=legends[i], linestyle=linestyles[i], linewidth=linewidths[i])
    plt.xlabel("epochs", fontsize=32)
    plt.ylabel(ylabel, fontsize=32)
    plt.title(title, fontsize=36)
    plt.xticks([0, epochs//2, epochs], [0, epochs//2, epochs], fontsize=28)
    plt.yticks([0, 0.2, 0.4], [0, 0.2, 0.4], fontsize=28)
    #plt.yticks(fontsize=28)
    plt.tight_layout()
    if save_flag:
        savefile=f"{results_folder}hist/{dataset_name} {ylabel}.png"
        plt.savefig(savefile)
    if plot_flag:
        plt.show()

def plot_affinity(aff_matrices, dataset_name, results_folder, plot_flag=True, save_flag=False, n_points=100):
    adj = tf.sparse.to_dense(aff_matrices[0])[:n_points,:n_points]
    aff_matrices = [adj, aff_matrices[-1]]

    # plot affinity matrix against adjacency
    c00, c01, c1 = 'ivory', 'navajowhite', 'darkgoldenrod'
    plt.figure(figsize=(6,3), dpi=600)   
    n_plots = len(aff_matrices)
    for k in range(n_plots):
        if k==0:
            c0 = c00
        else:
            c0 = c01
        aff_mat = aff_matrices[k][:n_points,:n_points]
        aff_mat = aff_mat.numpy()
        zeros = np.where(aff_mat<0.5)
        ones = np.where(aff_mat>=0.5)
        plt.subplot(1, n_plots, k+1)
        plt.scatter(zeros[0], n_points-zeros[1], color=c0, s=5)
        plt.scatter(ones[0], n_points-ones[1], color=c1, s=5)
        plt.xticks([])
        plt.yticks([])
        ax = plt.gca()
        for spine in ax.spines.values():
            spine.set_color('black')  # Set boundary color to blue
            #spine.set_linewidth(2)   # Optional: Set the boundary thickness
    plt.tight_layout()
    if save_flag:
        savefile=f"{results_folder}aff_plots/{dataset_name}.png"
        plt.savefig(savefile)
    if plot_flag:
        plt.show()

def build_global_negatives_block(
    pos_edge_index,      # torch.Tensor [2, E_pos]
    neg_edge_index,      # torch.Tensor [2, E_neg] (OGB official)
    num_nodes,
    K,
    block_size=50000
):
    def canon(u, v):
        return (u, v) if u <= v else (v, u)

    forbidden = set()

    # positives
    for u, v in pos_edge_index.t().tolist():
        forbidden.add(canon(u, v))

    # official negatives
    if neg_edge_index is not None and neg_edge_index.numel() > 0:
        for u, v in neg_edge_index.t().tolist():
            forbidden.add(canon(u, v))

    sampled = []
    sampled_set = set()

    # use official negatives first
    if neg_edge_index is not None and neg_edge_index.numel() > 0:
        for u, v in neg_edge_index.t().tolist():
            e = canon(u, v)
            if e not in sampled_set:
                sampled.append(e)
                sampled_set.add(e)
            if len(sampled) >= K:
                break

    # block sampling
    while len(sampled) < K:
        need = K - len(sampled)
        n_try = max(block_size, 2 * need)

        u = torch.randint(0, num_nodes, (n_try,))
        v = torch.randint(0, num_nodes, (n_try,))
        mask = u != v

        u = u[mask]
        v = v[mask]

        for ui, vi in zip(u.tolist(), v.tolist()):
            e = canon(ui, vi)
            if e in forbidden or e in sampled_set:
                continue
            sampled.append(e)
            sampled_set.add(e)
            if len(sampled) >= K:
                break

    return torch.tensor(sampled, dtype=torch.long).t()

def eval_link_pred_ogb(dataset_name, model, tf_test, torch_test, K):
    evaluator = Evaluator(name=dataset_name)

    # ---- positives (torch, for evaluator) ----
    pos_edge_index = torch_test.pos_edge_index
    if pos_edge_index.numel() == 0:
        raise ValueError("No positive edges in test set.")

    # ---- predict positives (TF model) ----
    pos_edges_tf = tf.cast(pos_edge_index.t(), tf.int64)
    y_pred_pos = model.forward(tf_test.x, pos_edges_tf)
    y_pred_pos = torch.from_numpy(y_pred_pos.numpy()).view(-1)

    # ---- build negatives (torch) ----
    neg_edge_index = build_global_negatives_block(
        pos_edge_index=pos_edge_index,
        neg_edge_index=torch_test.neg_edge_index,
        num_nodes=torch_test.num_nodes,
        K=K
    )

    # ---- predict negatives (TF model) ----
    neg_edges_tf = tf.cast(neg_edge_index.t(), tf.int64)
    # ---- predict negatives (TF model) ----
    neg_edges_tf = tf.cast(neg_edge_index.t(), tf.int64)
    neg_scores = model.forward(tf_test.x, neg_edges_tf)
    neg_scores = torch.from_numpy(neg_scores.numpy()).view(-1)
    
    num_pos = pos_edge_index.size(1)
    
    if dataset_name == "ogbl-citation2":
        # repeat same global negatives for each positive
        y_pred_neg = neg_scores.unsqueeze(0).repeat(num_pos, 1)
    else:
        y_pred_neg = neg_scores

    result = evaluator.eval({
        "y_pred_pos": y_pred_pos,
        "y_pred_neg": y_pred_neg
    })

    if dataset_name == "ogbl-citation2":
        metric_name = "mrr"
        metric_value = result["mrr_list"].mean().item()
    else:
        metric_name = {
            "ogbl-ppa": "hits@100",
            "ogbl-collab": "hits@50"
        }[dataset_name]
        metric_value = result[metric_name]

    # compute AUC too
    # ---- flatten predictions ----
    y_pos = y_pred_pos.detach().cpu().numpy()
    
    if y_pred_neg.ndim == 2:
        y_neg = y_pred_neg.detach().cpu().numpy().reshape(-1)
    else:
        y_neg = y_pred_neg.detach().cpu().numpy()
    
    # ---- build labels ----
    y_true = np.concatenate([
        np.ones_like(y_pos),
        np.zeros_like(y_neg)
    ])
    
    y_scores = np.concatenate([
        y_pos,
        y_neg
    ])
    
    # ---- compute AUC ----
    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = float("nan")
    
    return metric_name, metric_value, auc

def eval_link_pred(dataset_name, model, tf_test, torch_test):
    if dataset_name.startswith("ogbl"):
        OGB_NUM_NEGATIVES = {
            "ogbl-ppa": 1000,
            "ogbl-collab": 1000,
            "ogbl-citation2": 1000
        }
        K = OGB_NUM_NEGATIVES[dataset_name]

        return eval_link_pred_ogb(
            dataset_name,
            model,
            tf_test,
            torch_test,
            K
        )

    else:
        # Non-OGB stays unchanged if it already works
        raise NotImplementedError("Non-OGB evaluation not revised yet.")

def get_structure_info(data):

    n_nodes = data.x.shape[0]
    n_edges = data.edge_index.shape[1]

    # avg degree 
    avg_degree = n_edges/n_nodes

    # no of nodes with zero degree 
    active_nodes = len(torch.unique(data.edge_index))
    isolated_frac = (n_nodes - active_nodes) / n_nodes
    
    return(avg_degree, isolated_frac)

def graph_statistics(data):

    # ---- select positive edges ----
    if hasattr(data, "train_pos_edge_index"):
        pos_edge_index = data.train_pos_edge_index
    elif hasattr(data, "pos_edge_index"):
        pos_edge_index = data.pos_edge_index
    else:
        raise ValueError("No positive edge index found")

    num_nodes = data.num_nodes
    num_pos_edges = pos_edge_index.size(1)

    # ---- edge density (undirected) ----
    edge_density = num_pos_edges / (num_nodes * (num_nodes - 1))

    # ---- average degree ----
    avg_degree = (2 * num_pos_edges) / num_nodes

    print("Number of nodes:", num_nodes)
    print("Number of positive edges:", num_pos_edges)
    print("Edge density (pos only):", edge_density)
    print("Average degree (pos only):", avg_degree)

    return edge_density, avg_degree


