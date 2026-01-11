"""
program: utility routines for loading datasets, subgraohing and train-test splitting 

"""

# import libraries
from torch_geometric.datasets import Planetoid, WebKB, Actor, WikipediaNetwork, Amazon, HeterophilousGraphDataset
from ogb.linkproppred import PygLinkPropPredDataset
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, to_undirected, negative_sampling
import tensorflow as tf
import torch
import numpy as np
import random
import os

def convert_edge_index_to_tf(edge_index, n_nodes, n_edges):
    edge_index = tf.cast(edge_index, tf.int64)
    edge_index = tf.sparse.SparseTensor(indices=tf.transpose(edge_index), 
                     values=tf.ones(n_edges), dense_shape=[n_nodes, n_nodes])
    edge_index = tf.sparse.reorder(edge_index)
    return(edge_index)

class tf_GData:
  def __init__(self, torch_GData):
    self.x = tf.cast(torch_GData.x, tf.float32)
    if hasattr(torch_GData, 'y'):
        if torch_GData.y is not None:
            self.y = tf.cast(torch_GData.y, tf.float32)
        else:
            self.y = None
    else:
        self.y = None
    if torch_GData.edge_index is not None:
        self.edge_index = convert_edge_index_to_tf(torch_GData.edge_index, torch_GData.num_nodes, torch_GData.num_edges)
    if hasattr(torch_GData, 'pos_edge_index'):
        self.pos_edge_index = convert_edge_index_to_tf(torch_GData.pos_edge_index, torch_GData.num_nodes, torch_GData.n_pos)
    if hasattr(torch_GData, 'neg_edge_index'):
        self.neg_edge_index = convert_edge_index_to_tf(torch_GData.neg_edge_index, torch_GData.num_nodes, torch_GData.n_neg)
    self.num_nodes, self.num_features = torch_GData.x.shape
    self.num_edges = torch_GData.num_edges
    self.num_features = torch_GData.num_features
    self.n_pos = torch_GData.n_pos
    self.n_neg = torch_GData.n_neg

# convert a graph dataset from torch to tf
def convert_data_to_tf(data):
    def convert_edge_index_to_tf(edge_index, n_nodes, n_edges):
        edge_index = tf.cast(edge_index, tf.int64)
        edge_index = tf.sparse.SparseTensor(indices=tf.transpose(edge_index), 
                         values=tf.ones(n_edges), dense_shape=[n_nodes, n_nodes])
        edge_index = tf.sparse.reorder(edge_index)
        return(edge_index)
    
    data.x = tf.cast(data.x, tf.float32)
    if hasattr(data, 'y'):
        data.y = tf.cast(data.y, tf.float32)
    if data.edge_index is not None:
        data.edge_index = convert_edge_index_to_tf(data.edge_index, data.num_nodes, data.num_edges)
    if hasattr(data, 'pos_edge_index'):
        data.pos_edge_index = convert_edge_index_to_tf(data.pos_edge_index, data.num_nodes, data.n_pos)
    if hasattr(data, 'neg_edge_index'):
        data.neg_edge_index = convert_edge_index_to_tf(data.neg_edge_index, data.num_nodes, data.n_neg)
    data.num_features = data.x.shape[1]
    return(data)

def tf_to_torch(t):
    """
    Converts tf.Tensor or tf.SparseTensor to torch.Tensor
    """
    import torch
    import tensorflow as tf

    if isinstance(t, tf.SparseTensor):
        idx = t.indices.numpy().T
        return torch.tensor(idx, dtype=torch.long)

    # dense tf.Tensor
    return torch.from_numpy(t.numpy())

def tf_edge_index_to_torch(edge_index_tf):
    """
    Converts TF edge_index (dense or sparse) to torch [2, E]
    """
    import tensorflow as tf
    import torch

    if isinstance(edge_index_tf, tf.SparseTensor):
        idx = edge_index_tf.indices.numpy()
        return torch.tensor(idx.T, dtype=torch.long)

    # dense [2, E]
    return torch.from_numpy(edge_index_tf.numpy()).long()

# create trtain and test masks where not present
def get_mask(n_nodes):
    mask = np.array([1]*n_nodes, dtype=bool)
    step =  10 # 10% for test, uniform & not random to ensure reproducability 
    for i in range(round(n_nodes/step)):
        mask[step*i] = False
    train_mask = tf.reshape(tf.convert_to_tensor(mask), (-1,1))
    test_mask = tf.math.logical_not(train_mask)
    return(train_mask, test_mask)

def normalize_adj(edge_index, n_nodes):
    def d_half_inv(e, n_nodes):
        deg = [e.count(i) for i in range(n_nodes)]
        deg_inv_sqrt = [1/np.sqrt(d) if d!=0 else 0 for d in deg]
        return(deg_inv_sqrt)
    edges = edge_index.indices.numpy()
    vals = list(edge_index.values.numpy())
    n_edges = len(edges)
    deg_inv_sqrt_0 = d_half_inv(list(edges[:,0]), n_nodes)
    deg_inv_sqrt_1 = d_half_inv(list(edges[:,1]), n_nodes)
    v_norm = [vals[i]*deg_inv_sqrt_0[edges[i,0]]*deg_inv_sqrt_1[edges[i,1]] 
              for i in range(n_edges)]
    edge_index = tf.sparse.SparseTensor(indices=edge_index.indices, 
                    values=v_norm, dense_shape=[n_nodes, n_nodes])
    return(edge_index)

def load_ogbl(data_folder, dataset_name):
    #if dataset_name == "ogbl-citation2":
    #    make_undirected = False
    #else:
    #    make_undirected=True
    make_undirected=True
    os.environ["OGB_DISABLE_PROMPT"] = "1" 
    dataset = PygLinkPropPredDataset(
        name=dataset_name,
        root=data_folder + 'ogb'
    )
    data = dataset[0]

    # -------- Feature normalization --------
    data.x = data.x.float()
    x_norm = data.x.norm(p=2, dim=1, keepdim=True)
    data.x = data.x / x_norm.clamp(min=1e-12)

    # -------- Load official splits --------
    split = dataset.get_edge_split()
    
    if dataset_name == "ogbl-citation2":
        # ---- citation2 special format ----
        train_pos = torch.stack(
            [split["train"]["source_node"],
             split["train"]["target_node"]],
            dim=0
        )
    
        test_pos = torch.stack(
            [split["test"]["source_node"],
             split["test"]["target_node"]],
            dim=0
        )
    
        # Flatten negative targets
        src = split["test"]["source_node"]
        neg = split["test"]["target_node_neg"]  # [num_edges, num_neg]
    
        src = src.unsqueeze(1).repeat(1, neg.size(1))
        test_neg = torch.stack(
            [src.reshape(-1), neg.reshape(-1)],
            dim=0
        )
    
    else:
        # ---- all other ogbl datasets ----
        train_pos = split["train"]["edge"].t().contiguous()
        test_pos  = split["test"]["edge"].t().contiguous()
        test_neg  = split["test"]["edge_neg"].t().contiguous()


    # -------- Optional undirected conversion --------
    if make_undirected:
        train_pos = to_undirected(train_pos)
        test_pos  = to_undirected(test_pos)
        if dataset_name != "ogbl-citation2":
            test_neg  = to_undirected(test_neg)

    # -------- Remove self-loops (CONSISTENTLY) --------
    def remove_self_loops(edge_index):
        mask = edge_index[0] != edge_index[1]
        return edge_index[:, mask]

    train_pos = remove_self_loops(train_pos)
    test_pos  = remove_self_loops(test_pos)
    test_neg  = remove_self_loops(test_neg)

    # -------- Store in data --------
    data.train_pos_edge_index = train_pos
    data.test_pos_edge_index  = test_pos
    data.test_neg_edge_index  = test_neg

    # -------- Message passing graph --------
    data.edge_index = train_pos

    num_classes = dataset.num_classes  # kept for API consistency

    return data, num_classes

# load dataset
def load_dataset(data_folder, dataset_name, rand_train=False):
        
    if dataset_name[:4] == 'ogbl':
        data, n_classes = load_ogbl(data_folder, dataset_name)
    else:
        if dataset_name in ['Cora', 'CiteSeer', 'PubMed']:
            dataset = Planetoid(root=f'{data_folder}pyG', name=dataset_name, 
                        transform=NormalizeFeatures())
        if dataset_name in ['Cornell', 'Wisconsin', 'Texas']:
            dataset = WebKB(root=f'{data_folder}pyG', name=dataset_name, 
                        transform=NormalizeFeatures())
        if dataset_name in ['Squirrel', 'Chameleon']:
            dataset = WikipediaNetwork(root=f'{data_folder}pyG', name=dataset_name, 
                        transform=NormalizeFeatures())
        if dataset_name in ['Crocodile']:
            dataset = WikipediaNetwork(root=f'{data_folder}pyG', name=dataset_name, 
                            geom_gcn_preprocess=False, transform=NormalizeFeatures())
        if dataset_name in ['Actor']:
            dataset = Actor(root=f'{data_folder}pyG/Actor', 
                        transform=NormalizeFeatures())
        if dataset_name in ["Computers", "Photo"]:
            dataset = Amazon(root=f'{data_folder}pyG', name=dataset_name, 
                        transform=NormalizeFeatures())
        if dataset_name in ["Roman-empire", "Amazon-ratings", "Minesweeper", "Tolokers", "Questions"]:
            dataset = HeterophilousGraphDataset(root=f'{data_folder}pyG', name=dataset_name, 
                        transform=NormalizeFeatures())
    
        n_classes = dataset.num_classes 
        data = dataset[0]  # Get the first graph object.
        # convert to undirected graph
        data.edge_index = to_undirected(data.edge_index)
        # remove self loops 
        selfloops = data.edge_index[0,:]==data.edge_index[1,:]
        data.edge_index = data.edge_index[:,tf.logical_not(selfloops).numpy()]

    return(data, n_classes)

def get_subgraphs_ogbl(data, max_nodes, max_parts=10, min_nodes=100):

    def build_adj_list(edge_index, num_nodes):
        adj = [[] for _ in range(num_nodes)]
        src, dst = edge_index
        for u, v in zip(src.tolist(), dst.tolist()):
            adj[u].append(v)
            adj[v].append(u)
        return adj

    adj = build_adj_list(data.edge_index, data.num_nodes)
    seed_edges = data.train_pos_edge_index

    perm = torch.randperm(seed_edges.size(1))
    subgraphs = []
    i = 0

    while len(subgraphs) < max_parts and i < perm.numel():

        # ---- 1. seed edge ----
        u, v = seed_edges[:, perm[i]]
        nodes = set([int(u), int(v)])
        frontier = [int(u), int(v)]

        # ---- 2. BFS expansion ----
        while len(nodes) < max_nodes and frontier:
            curr = frontier.pop(0)
            nbrs = adj[curr]
            random.shuffle(nbrs)
            for nbr in nbrs:
                if len(nodes) >= max_nodes:
                    break
                if nbr not in nodes:
                    nodes.add(nbr)
                    frontier.append(nbr)

        if len(nodes) < min_nodes:
            i += 1
            continue

        nodes = torch.tensor(sorted(nodes), dtype=torch.long)

        # ---- 3. induce subgraph ----
        edge_index, _ = subgraph(
            nodes,
            data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes
        )

        train_pos, _ = subgraph(
            nodes,
            data.train_pos_edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes
        )

        # TRAIN NEGATIVES: only if they exist
        if hasattr(data, 'train_neg_edge_index'):
            train_neg, _ = subgraph(
                nodes,
                data.train_neg_edge_index,
                relabel_nodes=True,
                num_nodes=data.num_nodes
            )
        else:
            train_neg = None

        test_pos, _ = subgraph(
            nodes,
            data.test_pos_edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes
        )

        test_neg, _ = subgraph(
            nodes,
            data.test_neg_edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes
        )

        subgraphs.append(
            Data(
                x=data.x[nodes],
                edge_index=edge_index,
                train_pos_edge_index=train_pos,
                train_neg_edge_index=train_neg,   # may be None
                test_pos_edge_index=test_pos,
                test_neg_edge_index=test_neg,
                num_nodes=nodes.size(0)
            )
        )

        i += 1

    return subgraphs



# partition graph in subgraphs of a max number of nodes
def get_subgraphs(dataset_name, data, max_nodes, max_parts=10):
    
    # we need a minimum 100 edges for hits@100 and 50 edges for hits@50.
    if dataset_name[:4] == 'ogbl':
        return(get_subgraphs_ogbl(data, max_nodes, max_parts))

    n_nodes = data.num_nodes
    nodes = np.arange(n_nodes)
    np.random.shuffle(nodes)
    n_chunks = int(np.ceil(n_nodes/max_nodes))
    chunks = np.array_split(nodes, n_chunks)
    # remove last subgraph if too small
    if len(chunks) > 1 and len(chunks[-1]) < 100:
        chunks = chunks[:-1]
    if len(chunks) > max_parts:
        chunks = chunks[:max_parts]
    if len(chunks) < max_parts:
        chunks = (chunks*max_parts)[:max_parts]

    subgraphs = []
    chunk_count = 0 # may go upto max_parts
    for selected_nodes in chunks:
    
        selected_nodes = torch.tensor(sorted(selected_nodes), dtype=torch.long)
        
        # Extract the subgraph
        subgraph_edge_index = subgraph(selected_nodes, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)[0]
        n_edges = subgraph_edge_index.shape[1]
        subgraph_data = Data(x=data.x[selected_nodes], edge_index=subgraph_edge_index, num_nodes=len(selected_nodes))
        if hasattr(data, 'y'):
            if data.y is not None:
                subgraph_data = Data(x=data.x[selected_nodes], y=data.y[selected_nodes], edge_index=subgraph_edge_index, num_nodes=len(selected_nodes))
        subgraphs.append(subgraph_data)
        chunk_count += 1
        if chunk_count>= max_parts:
            break
    del data
    return(subgraphs)
        
# returns single subgraph with randomly chosen max nodes 
# also includes y if exists - not the case yet for get_subgraphs
def get_random_subgraph(data, max_nodes, selected_nodes=None):
    if selected_nodes is None:
        # Randomly select node indices
        selected_nodes = sorted(np.random.choice(range(data.num_nodes), max_nodes, replace=False))
        
    selected_nodes = torch.tensor(selected_nodes, dtype=torch.long)
            
    # Extract the subgraph
    subgraph_edge_index = subgraph(selected_nodes, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)[0]
    if hasattr(data, 'y'):
        if data.y is not None:
            subgraph_data = Data(x=data.x[selected_nodes], y=data.y[selected_nodes], edge_index=subgraph_edge_index, num_nodes=max_nodes)
            return(subgraph_data)
    subgraph_data = Data(x=data.x[selected_nodes], edge_index=subgraph_edge_index, num_nodes=max_nodes)
    return(subgraph_data)
    
def build_train_test(sub):

    train_pos = sub.train_pos_edge_index
    train_neg = negative_sampling(
        edge_index=train_pos,
        num_nodes=sub.num_nodes,
        num_neg_samples=train_pos.size(1)
    )

    n_pos = train_pos.size(1)
    n_neg = train_neg.size(1)

    data_train = Data(
        x=sub.x,
        edge_index=sub.edge_index,
        pos_edge_index=train_pos,
        neg_edge_index=train_neg,
        num_nodes=sub.num_nodes,
        n_pos=n_pos,
        n_neg=n_neg
    )

    data_test = Data(
        x=sub.x,
        edge_index=sub.edge_index,
        pos_edge_index=sub.test_pos_edge_index,
        neg_edge_index=sub.test_neg_edge_index,
        num_nodes=sub.num_nodes,
        n_pos=sub.test_pos_edge_index.size(1),
        n_neg=sub.test_neg_edge_index.size(1)
    )

    return data_train, data_test


def split_data_on_edges(dataset_name, data, train_frac=0.8):

    def get_non_edge_index(n_nodes, edge_index):
        # generate random points of non-edges, same number of edges
        # initially taken double count to address removal due to:
            # self-loops & duplicates & overlap with edges
        n_edges = edge_index.shape[1]
        non_edge_index = np.random.randint(1, n_nodes, size=(2, int(n_edges*2.0)))
        valid_flags = non_edge_index[0]!=non_edge_index[1] # remove self-loops
        non_edge_index = non_edge_index[:, valid_flags]
        non_edge_index_set = set([tuple(t) for t in np.transpose(non_edge_index)])
        edge_index_set = set([tuple(t) for t in np.transpose(edge_index)])
        non_edge_index = list(non_edge_index_set - edge_index_set)
        non_edge_index = np.transpose(non_edge_index[:n_edges])
        #n_edges = non_edge_index.shape[0]
        # sort the index    
        lexsorted_indices = np.lexsort((non_edge_index[1, :], non_edge_index[0, :]))
        non_edge_index = non_edge_index[:, lexsorted_indices]
        return(torch.from_numpy(non_edge_index))
    
    def split_edges(edge_index, train_frac):
        n_edges = edge_index.shape[1]
        train_idx = np.random.choice(n_edges, int(train_frac*n_edges), replace=False)
    
        train_mask = np.zeros(n_edges, dtype=int)
        train_mask[train_idx] = 1
        train_mask = train_mask.astype(bool)
        test_mask = np.logical_not(train_mask)
    
        train_edge_index = edge_index[:, train_mask]
        test_edge_index = edge_index[:, test_mask]
        return(train_edge_index, test_edge_index)
    
    if dataset_name[:4] == 'ogbl':
        return(build_train_test(data))

    edge_index = data.edge_index
    n_nodes, n_features = data.num_nodes, data.num_features

    # generate non_edge_index using edge_index
    non_edge_index = get_non_edge_index(n_nodes, edge_index)

    if train_frac is None: # no split, but create data_train in right format
        
        n_edges = edge_index.shape[1]
        n_pos_edges = n_edges
        n_neg_edges = non_edge_index.shape[1]
        if hasattr(data, 'y'):
            data_train = Data(x=data.x, y=data.y, edge_index = edge_index,
                              pos_edge_index=edge_index, 
                              neg_edge_index=non_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_edges, 
                              n_pos=n_pos_edges, n_neg=n_neg_edges)
        else:
            data_train = Data(x=data.x, edge_index = edge_index,
                              pos_edge_index=edge_index, 
                              neg_edge_index=non_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_edges, 
                              n_pos=n_pos_edges, n_neg=n_neg_edges)
        data_test = None

    else:
        
        # split both edge and non-edge into train and test
        train_pos_edge_index, test_pos_edge_index = split_edges(data.edge_index, train_frac=train_frac)
        train_neg_edge_index, test_neg_edge_index = split_edges(non_edge_index, train_frac=train_frac)
        n_train_edges = train_pos_edge_index.shape[1]
        n_test_edges = test_pos_edge_index.shape[1]
        
        if hasattr(data, 'y'):
            data_train = Data(x=data.x, y=data.y, edge_index = train_pos_edge_index,
                              pos_edge_index=train_pos_edge_index, 
                              neg_edge_index=train_neg_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_train_edges, 
                              n_pos=n_train_edges, n_neg=n_train_edges)
            data_test = Data(x=data.x, y=data.y, edge_index = test_pos_edge_index,
                              pos_edge_index=test_pos_edge_index, 
                              neg_edge_index=test_neg_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_test_edges, 
                              n_pos=n_test_edges, n_neg=n_test_edges)
        else:
            data_train = Data(x=data.x, y=data.y, edge_index = train_pos_edge_index,
                              pos_edge_index=train_pos_edge_index, 
                              neg_edge_index=train_neg_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_train_edges, 
                              n_pos=n_train_edges, n_neg=n_train_edges)
            data_test = Data(x=data.x, y=data.y, edge_index = test_pos_edge_index,
                              pos_edge_index=test_pos_edge_index, 
                              neg_edge_index=test_neg_edge_index, num_nodes=n_nodes, 
                              num_features=n_features, num_edges=n_test_edges, 
                              n_pos=n_test_edges, n_neg=n_test_edges)
            
    return(data_train, data_test)

