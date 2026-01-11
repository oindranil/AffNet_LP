import tensorflow as tf
#from utils import eval_link_pred
import os

# given true and predicted values of binary tensor
# compute TP, FP, TN, FN & F1-score
def F_loss(y_true, y_pred):
    eps = 1e-8

    y_diff = y_true - y_pred
    mismatches = tf.abs(y_diff)
    matches = 1 - mismatches

    tp = tf.reduce_sum(matches * y_pred)
    fp = tf.reduce_sum(mismatches * y_pred)
    fn = tf.reduce_sum(mismatches * (1 - y_pred))    

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    f1 = 2 * precision * recall / (precision + recall + eps)
    return 1 - f1

# Custom pooling Layer: ignores cells outside loss-mask
class PoolingLayer(tf.keras.layers.Layer):
    def __init__(self):
        super(PoolingLayer, self).__init__()

    def call(self, inputs):
        # Apply pooling on the inputs
        pooled = tf.reduce_max(inputs, axis=0)
        return(pooled)

# Custom Scaling Layer: scales input to the range [0, 1]
class ScalingLayer(tf.keras.layers.Layer):
    def __init__(self):
        super(ScalingLayer, self).__init__()

    def call(self, inputs):
        scaled = (inputs + 1)/2 # convert to (0,1)
        return(scaled)

# Custom Exponentiation Layer: raises inputs to learnable beta
class ExponentiationLayer(tf.keras.layers.Layer):
    def __init__(self, sep_learning):
        super(ExponentiationLayer, self).__init__()
        # Define a learnable parameter for exponentiation
       	self.beta = self.add_weight(
       	    name="beta", shape=(),
       	    initializer=tf.keras.initializers.Constant(1.0),
       	    trainable=True,
       	    constraint=tf.keras.constraints.NonNeg()
       	)

    def call(self, inputs):
        # Apply beta-exponentiation
        x = tf.math.pow(inputs, self.beta) # apply beta
        
        return(x)

# Embedding Layer
class DenseLayer(tf.keras.layers.Layer):
    def __init__(self, in_nodes, out_nodes):
        super(DenseLayer, self).__init__()
        self.W = self.add_weight(name='W',
            shape=[in_nodes, out_nodes],
            initializer=tf.random_normal_initializer())

    def call(self, X):
        # Apply embedding on the X
        X_emb = tf.linalg.matmul(X, self.W)
        return(X_emb)

class AffinityLayer(tf.keras.layers.Layer):
    def __init__(self, n_nodes, emb_features, n_heads):
        super(AffinityLayer, self).__init__()
        self.n_heads = n_heads
        self.emb_features = emb_features

        # Head-specific, node-specific embeddings
        # Shape: [H, N, D]
        self.Z = self.add_weight(
            name='Z',
            shape=[n_heads, n_nodes, emb_features],
            initializer=tf.random_normal_initializer(),
            trainable=True
        )

    def call(self, X, edges):
        """
        X     : [N, D] node embeddings
        edges : [E, 2] edge list (src, dst)

        returns:
            edge_scores : [E] pooled over heads
        """

        src = edges[:, 0]   # i
        dst = edges[:, 1]   # j

        # Gather head-specific source embeddings
        # Z_hi: [H, E, D]
        Z_hi = tf.gather(self.Z, src, axis=1)

        # Gather destination embeddings
        # X_j: [E, D]
        X_j = tf.gather(X, dst)

        # Expand X_j for heads: [H, E, D]
        X_j = tf.expand_dims(X_j, axis=0)

        # Dot product <Z_hi, X_j>
        dot = tf.reduce_sum(Z_hi * X_j, axis=-1)   # [H, E]

        # Norms
        Z_norm = tf.linalg.norm(Z_hi, axis=-1)      # [H, E]
        X_norm = tf.linalg.norm(X_j, axis=-1)       # [H, E]

        # Cosine similarity
        scores = dot / (Z_norm * X_norm + 1e-6)     # [H, E]

        # Pool over heads
        edge_scores = tf.reduce_max(scores, axis=0)  # [E]

        return edge_scores

# Define a model that uses the custom layers
class AffNet(tf.keras.Model):
    def __init__(self, dataset_name, n_nodes, n_features, is_directed, 
                 emb_features, n_heads, sep_learning):
        super(AffNet, self).__init__()

        self.dataset_name = dataset_name
        self.n_nodes = n_nodes
        self.n_features = n_features
        self.emb_features = emb_features
        self.n_heads = n_heads
        self.is_directed = is_directed
        self.sep_learning = sep_learning

        # Add the layers
        self.dense_layer = DenseLayer(n_features, emb_features)
        self.affinity_layer = AffinityLayer(n_nodes, emb_features, n_heads)
        self.scaling_layer = ScalingLayer()
        self.exponentiation_layer = ExponentiationLayer(sep_learning)
        self.pooling_layer = PoolingLayer()

    def forward(self, X, edges):
        """
        Undirected affinity: score(u, v) == score(v, u)
        """
    
        # node embeddings
        X_emb = self.dense_layer(X)
    
        # forward direction (u, v)
        scores_uv = self.affinity_layer(X_emb, edges)
        scores_uv = self.scaling_layer(scores_uv)
        scores_uv = self.exponentiation_layer(scores_uv)
    
        # reverse direction (v, u)
        edges_rev = tf.stack([edges[:, 1], edges[:, 0]], axis=1)
        scores_vu = self.affinity_layer(X_emb, edges_rev)
        scores_vu = self.scaling_layer(scores_vu)
        scores_vu = self.exponentiation_layer(scores_vu)
    
        # symmetric score
        edge_scores = 0.5 * (scores_uv + scores_vu)
    
        return tf.expand_dims(edge_scores, axis=1)
    
    def train_model(self, data_train, data_test, epochs, optim):    
        # --- keep deterministic flags disabled ---
        os.environ["TF_DETERMINISTIC_OPS"] = "0"
        os.environ["TF_CUDNN_DETERMINISTIC"] = "0"
        print("TF_DETERMINISTIC_OPS =", os.environ.get("TF_DETERMINISTIC_OPS"))
    
        # --- prepare training edges and labels ---
        pos_edge_index, neg_edge_index = data_train.pos_edge_index, data_train.neg_edge_index
    
        pos_edges = pos_edge_index.indices   # [E_pos, 2]
        neg_edges = neg_edge_index.indices   # [E_neg, 2]
    
        edges = tf.concat([pos_edges, neg_edges], axis=0)   # [E, 2]
        labels = tf.concat([
            tf.ones((tf.shape(pos_edges)[0], 1)),
            tf.zeros((tf.shape(neg_edges)[0], 1))
        ], axis=0)                                           # [E, 1]
    
        # --- training history ---
        hist_loss, hist_aff, hist_metric = [], [], []
    
        # --- EDGE BATCHING PARAMETERS ---
        edge_batch_size = 50000   # safe starting value for RTX 2060
        num_edges = tf.shape(edges)[0]
    
        print("    ", end='')
        for e in range(epochs):
            print(f"\rTraining affinity model ... {int(100*e/epochs):>3}%", end="", flush=True)
    
            epoch_loss = 0.0
            num_batches = 0
    
            # --- batch over edges ---
            for start in range(0, num_edges, edge_batch_size):
                end = tf.minimum(start + edge_batch_size, num_edges)
    
                edges_b = edges[start:end]
                labels_b = labels[start:end]
    
                with tf.GradientTape() as tape:
                    affinity_b = self.forward(data_train.x, edges_b)  # [B, 1]
                    loss_b = F_loss(labels_b, affinity_b)
    
                grads = tape.gradient(loss_b, self.trainable_weights)
                optim.apply_gradients(zip(grads, self.trainable_weights))
    
                epoch_loss += loss_b.numpy()
                num_batches += 1
    
            # --- record mean epoch loss ---
            hist_loss.append(epoch_loss / num_batches)
    
        print("\b\b\b\b... done. ")
        return hist_loss, hist_aff, hist_metric

    def get_affinity_score(self, X):
        node_ids = tf.range(self.n_nodes)
        self_edges = tf.stack([node_ids, node_ids], axis=1)  # [N, 2]
    
        scores = self.forward(X, self_edges)  # [N, 1]
        return tf.reduce_mean(scores)

def compute_affinty(dataset_name, data_train, data_test, emb_features, heads, is_directed, sep_learning, init_lr, epochs):
    # create & train affinity model
    affinity_model = AffNet(dataset_name, data_train.num_nodes, data_train.num_features, 
                is_directed, emb_features, heads, sep_learning)        
    optim = tf.keras.optimizers.Adam(learning_rate=init_lr)
    hist_loss, hist_aff, hist_metric = affinity_model.train_model(data_train, data_test, epochs, optim)
    
    # compute affinity score
    aff_h = affinity_model.get_affinity_score(data_train.x)
    beta = affinity_model.exponentiation_layer.beta.numpy() 

    return(affinity_model, aff_h, beta, hist_loss, hist_aff, hist_metric)

