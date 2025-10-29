# **Reinforcement Learning Algorithm in RG-Explainer**

## **1. System Architecture Overview**

The RG-explainer implements a **sophisticated two-agent hierarchical reinforcement learning system** that operates in two phases:

1. **Generator (G)**: A policy gradient RL agent that learns to sequentially construct optimal subgraph explanations
2. **Locator (L)**: A secondary RL agent that learns to select optimal seed nodes for the Generator

## **2. Detailed Graph Representation and Environment**

### **2.1 Graph Data Structure (`components/graph.py`)**

The `Graph` class provides the foundational data structures:

```python
class Graph:
    def __init__(self, edges):
        self.edge_index = torch.tensor(edges)
        self.neighbors = collections.defaultdict(set)  # Adjacency list
        self.adj_mat = sp.csr_matrix()  # Sparse adjacency matrix
        self.n_nodes = int  # Total number of nodes
        self.isolated_nodes = set()  # Nodes with no edges
```

**Key Methods:**
- `outer_boundary(nodes)`: Returns the set of nodes directly connected to the current subgraph
- `k_ego(nodes, k)`: Computes k-hop ego network around given nodes
- `check_valid_expansion(expansion)`: Validates if a node sequence forms a valid connected subgraph
- `subgraph_depth(nodes)`: Computes the maximum depth from seed to any node in subgraph

### **2.2 Expansion Environment (`ExpansionEnv` class)**

The RL environment manages the sequential subgraph construction:

```python
class ExpansionEnv:
    def __init__(self, graph: Graph, selected_nodes: List[List[int]], max_size: int):
        self.max_size = max_size  # Maximum subgraph size (default: 20)
        self.graph = graph
        self.trajectories = None  # Current subgraph being constructed
        self.dones = None  # Episode termination flags
```

**State Transitions:**
- **Initial State**: Start with seed nodes only
- **Action Space**: Select next node from `outer_boundary(current_subgraph)` OR choose EOS (stop)
- **Termination Conditions**:
  1. Agent chooses EOS action
  2. Subgraph reaches `max_size` (20 nodes)
  3. No more valid candidates in outer boundary
  4. Maximum depth constraint violated

## **3. Detailed Graph Convolution Mechanism**

### **3.1 GraphConv Implementation**

The `GraphConv` class implements a **personalized PageRank-style** convolution:

```python
class GraphConv:
    def __init__(self, graph: Graph, k: int = 3, alpha: float = 0.85):
        self.k = k  # Number of propagation steps
        self.alpha = alpha  # Teleportation probability
        self.normlized_adj_mat = self._normalize_adj(graph.adj_mat)
```

**Mathematical Formulation:**
```python
def forward(self, x: sp.spmatrix):
    init_val = x
    for _ in range(self.k):
        x = self.alpha * (self.normlized_adj_mat @ x) + (1 - self.alpha) * init_val
    return x
```

This implements: **H^(k+1) = α * ÃH^(k) + (1-α) * H^(0)**

Where:
- `Ã` is the symmetrically normalized adjacency matrix: `Ã = D^(-1/2) A D^(-1/2)`
- `α = 0.85` is the teleportation probability (PageRank-style)
- `k = 3` is the number of propagation layers
- This creates rich node embeddings that capture multi-hop neighborhood information

## **4. Detailed Agent Architecture**

### **4.1 Neural Network Components (`Agent` class)**

```python
class Agent(nn.Module):
    def __init__(self, hidden_size=64, with_attr=False, attr_size=-1, norm_type=None):
        # Embedding layers
        self.seed_embedding = nn.Linear(1, hidden_size, bias=False)
        self.node_embedding = nn.Linear(1, hidden_size, bias=False)
        self.attr_embedding = nn.Linear(attr_size, hidden_size)  # Optional
        
        # Feature transformation
        self.input_mapping = nn.Sequential(
            make_linear_block(hidden_size, hidden_size, Swish, norm_type),
            make_linear_block(hidden_size, hidden_size, Swish, norm_type)
        )
        
        # Attention-based pooling
        self.pooling_layer = nn.Sequential(SelfAttnPooling(hidden_size), Swish())
        
        # Output heads
        self.value_layer = nn.Linear(hidden_size, 1)  # State value
        self.node_score_layer = nn.Linear(hidden_size, 1, bias=False)  # Node scores
        self.stopping_score_layer = nn.Linear(hidden_size, 2, bias=False)  # Stop/continue
```

### **4.2 Forward Pass Details**

```python
def forward(self, x_attrs, x_seeds, x_nodes, indptr):
    # 1. Combine embeddings
    h = self.seed_embedding(x_seeds.unsqueeze(1)) + self.node_embedding(x_nodes.unsqueeze(1))
    if self.with_attr:
        h += self.attr_embedding(x_attrs)
    
    # 2. Feature transformation
    h = self.input_mapping(h)  # [n_nodes, hidden_size]
    
    # 3. Compute node scores
    node_scores = self.node_score_layer(h).squeeze(1)  # [n_nodes]
    
    # 4. For each subgraph in batch
    batch = []
    for startpoint, endpoint, candidate_endpoint in indptr:
        # Global representation via self-attention
        global_z = self.pooling_layer(h[startpoint:endpoint])  # [1, hidden_size]
        
        # State value estimation
        value = self.value_layer(global_z).squeeze()
        
        # Action logits
        node_logits = torch.log_softmax(node_scores[startpoint:candidate_endpoint], 0)
        stopping_logits = torch.log_softmax(self.stopping_score_layer(global_z), 1).squeeze(0)
        
        # Combine node selection and stopping into single action space
        logits = torch.cat([node_logits + stopping_logits[0], stopping_logits[1:]], dim=0)
        batch.append([logits, value])
    
    return batch_logits, values
```

### **4.3 Self-Attention Pooling**

```python
class SelfAttnPooling(nn.Module):
    def forward(self, x):  # x: [n_nodes, hidden_size]
        w = self.score_layer(x)  # [n_nodes, 1]
        w = torch.softmax(w, -2)  # [n_nodes, 1] - attention weights
        return (x * w).sum(-2, keepdim=True)  # [1, hidden_size] - weighted sum
```

## **5. Detailed Training Algorithm**

### **5.1 Policy Gradient with Monte Carlo Rollouts**

The core training method is `train_from_rewards()`:

```python
def train_from_rewards(self, seeds: List[int], score_fn):
    # 1. Sample trajectories using current policy
    selected_nodes, logps, values, entropys = self.sample_episodes(seeds)
    lengths = torch.LongTensor([len(x) for x in selected_nodes]).to(self.device)
    
    # 2. Compute reward matrix
    rewards = np.zeros(logps.shape, dtype=np.float32)
    final_scores = score_fn(selected_nodes)  # Terminal rewards
    
    # Place terminal rewards at the end of each trajectory
    rewards[np.arange(logps.size(0)), lengths.cpu().numpy() - 2] = final_scores
    
    # 3. Monte Carlo rollouts for intermediate rewards
    if self.n_rollouts > 0:
        for k in range(2, logps.shape[1] + 1):  # For each intermediate step
            valid_idx = [i for i, x in enumerate(selected_nodes) 
                        if len(x) >= k and x[k-1] != 'EOS' 
                        and len(self.graph.outer_boundary(x[:k]))]
            
            if len(valid_idx):
                # Sample rollouts from intermediate states
                rollouts = self.sample_rollouts([selected_nodes[i][:k] for i in valid_idx])
                
                # Compute average rewards from rollouts
                for i, samples in zip(valid_idx, rollouts):
                    rewards[i, k-2] = np.mean(score_fn(samples))
    
    # 4. Compute policy gradient loss
    rewards = torch.from_numpy(rewards).float().to(self.device)
    mask = torch.arange(rewards.size(1), device=self.device).expand(bs, -1) < (lengths - 1).unsqueeze(1)
    mask = mask.float()
    n = mask.sum()
    
    policy_loss = -(rewards * logps * mask).sum() / n
    policy_loss.backward()
    self.optimizer.step()
```

### **5.2 Monte Carlo Rollout Strategy**

The system uses **n_rollouts = 5** Monte Carlo samples for each intermediate state:

```python
def sample_rollouts(self, prefix: List[List[int]], max_size: Optional[int] = None):
    if bs * self.n_rollouts > 10000:  # Memory optimization
        return self._sample_rollouts_loop(prefix, max_size)
    else:
        return self._sample_rollouts_batch(prefix, max_size)

def _sample_rollouts_batch(self, prefix, max_size=None):
    # Efficient batch processing
    env = ExpansionEnv(self.graph, prefix * self.n_rollouts, max_size)
    with torch.no_grad():
        trajectories, *_ = self._sample_trajectories(env)
    
    # Reshape results
    rollouts = []
    for i in range(self.n_rollouts):
        rollouts.append(trajectories[i*bs:(i+1)*bs])
    return list(zip(*rollouts))
```

## **6. Detailed Reward Function**

The reward function combines **four distinct objectives**:

```python
def score_fn(self, cs):
    # Remove EOS tokens
    cs = [x[:-1] if x[-1] == 'EOS' else x for x in cs]
    batch_g = [self.prepare_graph(i, x) for i, x in enumerate(cs)]
    
    # 1. PREDICTION LOSS (Primary objective)
    if self.task == "node_task":
        masked_preds = [self.trained_model(self.nodefeats, g)[cs[i][0]] for i, g in enumerate(batch_g)]
        original_preds = [self.original_preds[x[0]] for i, x in enumerate(cs)]
    else:  # graph_task
        batch_g_id = [self.get_g_id(x, True) for x in cs]
        masked_preds = [self.trained_model(self.ind_nodefeats[g_id], g - self.each_g_start_nid[g_id]) 
                       for g_id, g in zip(batch_g_id, batch_g)]
        original_preds = [self.original_preds[g_id] for g_id in batch_g_id]
    
    masked_preds = torch.stack(masked_preds).squeeze()
    original_preds = torch.stack(original_preds)
    
    # Cross-entropy loss between masked and original predictions
    v = torch.nn.functional.cross_entropy(masked_preds, original_preds, reduction='none')
    
    # 2. SIZE REGULARIZATION (Sparsity constraint)
    if args.size_reg > 0:  # default: 0.01
        v += args.size_reg * torch.FloatTensor([g.size()[1] for g in batch_g])
    
    # 3. RADIUS PENALTY (Depth constraint)
    if args.radius_penalty > 0:  # default: 0.1
        v += args.radius_penalty * torch.FloatTensor([self.graphs.subgraph_depth(x) for x in cs])
    
    # 4. SIMILARITY LOSS (Embedding preservation)
    if args.sim_reg > 0:  # default: 1.0
        if self.task == "node_task":
            masked_embeds = [self.trained_model.embedding(self.nodefeats, g)[cs[i][0]] 
                           for i, g in enumerate(batch_g)]
            sim_loss = [torch.norm(masked_embeds[i] - self.original_embeds[x[0]]) 
                       for i, x in enumerate(cs)]
        else:
            masked_embeds = [self.trained_model.graph_embedding(self.ind_nodefeats[g_id], 
                                                               g - self.each_g_start_nid[g_id]) 
                           for g_id, g in zip(batch_g_id, batch_g)]
            sim_loss = [torch.norm(masked_embeds[i] - self.g_embeds[g_id]) 
                       for i, g_id in enumerate(batch_g_id)]
        v += args.sim_reg * torch.stack(sim_loss)
    
    # Return negative loss as reward
    return -v.detach().numpy()
```

## **7. Detailed Training Process**

### **7.1 Two-Phase Training Strategy**

#### **Phase 1: Pretraining**
```python
def pretrain(self):
    # Generator pretraining on ground truth subgraphs
    pretrain_g(self.g, self.pretrain_nodes, self.pretrain_eval_nodes, 
               args.max_size, args.pretrain_g_batch_size, args.pretrain_set, 
               self.score_fn, self.args.dataset, writer=None, use_set=True)
```

**Generator Pretraining:**
- Uses supervised learning on ground truth explanations
- Two modes: `train_from_sets()` and `train_from_lists()`
- `train_from_sets()`: Learns to construct subgraphs by selecting from ground truth sets
- `train_from_lists()`: Learns to follow exact ground truth node sequences

**Locator Pretraining:**
- Uses KL divergence loss: `nn.KLDivLoss()`
- Learns to predict which nodes in a community make good seeds
- Trains for `pretrain_l_iter = 200` epochs

#### **Phase 2: RL Fine-tuning**
```python
def run(self):
    self.pretrain()
    
    for i_epoch in range(args.n_epochs):  # default: 50 epochs
        if self.task == "graph_task":
            if i_epoch == 0 or i_epoch % 5 == 0:
                # Update Locator every 5 epochs
                self.train_l(args.n_l_updates, args.update_l_sample_rate)
        
        # Update Generator every epoch
        self.train_g_step(g_it)
        
        # Evaluate every epoch
        if (i_epoch + 1) % args.eval_every == 0:
            auc = self.evaluate_and_print(f'Epoch {i_epoch+1:4d}')
```

### **7.2 Hyperparameter Configuration**

From the training logs and settings:

```python
# Core RL Parameters
n_rollouts = 5                    # Monte Carlo samples per intermediate state
max_size = 20                     # Maximum subgraph size
hidden_size = 64                  # Neural network hidden dimension
g_lr = 0.01                       # Generator learning rate
l_lr = 0.01                       # Locator learning rate
g_batch_size = 128                # Generator batch size
n_epochs = 50                     # Training epochs

# Regularization Parameters
size_reg = 0.01                   # Size regularization weight
sim_reg = 1.0                     # Similarity regularization weight  
radius_penalty = 0.1              # Depth penalty weight
entropy_coef = 0.0                # Entropy regularization (disabled)

# Pretraining Parameters
pretrain_set = 25                 # Generator pretraining epochs
pretrain_l_iter = 200             # Locator pretraining epochs
pretrain_g_batch_size = 32        # Pretraining batch size
pretrain_l_sample_rate = 1.0      # Locator pretraining sample rate
update_l_sample_rate = 0.2        # Locator update sample rate

# Graph Parameters
n_hop = 3                         # Neighborhood radius
alpha = 0.85                      # GraphConv teleportation probability
k = 3                             # GraphConv propagation steps
```

## **8. Detailed Action Selection and Sampling**

### **8.1 Action Space Design**

The agent has a **hybrid action space**:
- **Node Selection**: Choose from `outer_boundary(current_subgraph)` 
- **Stop Action**: Choose EOS to terminate expansion

```python
def _sample_actions(self, batch_logits: List) -> (List, List, List):
    batch = []
    for logits in batch_logits:
        ps = torch.exp(logits)  # Convert logits to probabilities
        entropy = -(ps * logits).sum()  # Compute entropy for regularization
        action = torch.multinomial(ps, 1).item()  # Sample action
        logp = logits[action]  # Get log probability
        batch.append([action, logp, entropy])
    return actions, logps, entropys
```

### **8.2 State Representation**

At each step, the agent receives:
- **Node Embeddings**: From GraphConv propagation
- **Seed Embeddings**: Special embeddings for the starting nodes
- **Attribute Embeddings**: Optional node features
- **Global Context**: Self-attention pooled representation of current subgraph

## **9. Detailed Evaluation Metrics**

The system evaluates explanations using **AUC (Area Under Curve)**:

```python
class AUCEvaluation:
    def get_score(self, explanations):
        # Compute AUC between ground truth and generated explanations
        # Measures how well the RL agent identifies important nodes
```

From training logs, we see detailed metrics:
- `p_loss`: Prediction loss (cross-entropy)
- `size_loss`: Size regularization penalty
- `sim_loss`: Similarity loss
- `r_p`: Radius penalty
- `sgs`: Generated subgraph node IDs

## **10. Memory and Computational Optimizations**

### **10.1 Sparse Matrix Operations**
- Uses `scipy.sparse` for efficient graph operations
- Adjacency matrix stored as CSR format
- Node embeddings computed via sparse matrix multiplication

### **10.2 Batch Processing**
- Processes multiple subgraphs simultaneously
- Dynamic batching based on memory constraints (`> 10000` threshold)
- Efficient rollout sampling with tensor operations

### **10.3 Gradient Computation**
- Uses policy gradient without value function baseline (simplified)
- Entropy regularization disabled (`entropy_coef = 0.0`)
- Focuses purely on policy optimization

## **11. Theoretical Foundation**

This implementation is based on **REINFORCE with Monte Carlo rollouts**:

**Policy Gradient Theorem:**
∇J(θ) = E[∑(t=0 to T) ∇log π(a_t|s_t) * R_t]

Where:
- `π(a_t|s_t)` is the policy (neural network output)
- `R_t` is the reward-to-go from time step t
- Monte Carlo rollouts provide better estimates of `R_t`

**Credit Assignment:**
The Monte Carlo rollouts help with the **credit assignment problem** in long sequential decisions by providing more accurate intermediate rewards, rather than just using the final terminal reward for all intermediate actions.

This sophisticated RL system effectively learns to generate high-quality graph explanations by balancing multiple objectives through a carefully designed reward function and leveraging both supervised pretraining and reinforcement learning fine-tuning.