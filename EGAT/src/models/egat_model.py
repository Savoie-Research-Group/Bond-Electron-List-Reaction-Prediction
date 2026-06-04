import torch
import torch.nn as nn
from src.models.egat.egat_layers.edge_gat_learnable import EGATConv
from src.models.egat.aggregator import SumAggregator, MeanAggregator, WeightedSumAggregator, WeightedMeanAggregator
import dgl

class EGATModel(torch.nn.Module):
    def __init__(self, in_node_feats: int, in_edge_feats: int, 
                 hidden_dim: int,
                 out_node_feats: int, out_edge_feats: int, 
                 num_heads: int,
                 num_layers: int,
                 aggregator: str = "sum",
                 mixing_method: str = "concat"):
        super(EGATModel, self).__init__()
        self.in_node_feats = in_node_feats
        self.in_edge_feats = in_edge_feats
        self.out_node_feats = out_node_feats
        self.out_edge_feats = out_edge_feats
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.aggregator = aggregator
        self.mixing_method = mixing_method
        self.hidden_dim = hidden_dim

        # Create the first layer
        self.conv1 = EGATConv(in_node_feats=self.in_node_feats, in_edge_feats=self.in_edge_feats, 
                              out_node_feats=self.hidden_dim, out_edge_feats=self.hidden_dim,
                               num_heads=self.num_heads)
        
        # Create the intermediate layers
        if num_layers > 1:
            self.conv_layers = nn.ModuleList([EGATConv(in_node_feats=self.hidden_dim*self.num_heads, in_edge_feats=self.hidden_dim*self.num_heads, 
                              out_node_feats=self.hidden_dim, out_edge_feats=self.hidden_dim, 
                              num_heads=self.num_heads) for _ in range(num_layers-1)])
        else:
            self.conv_layers = None
        # Create the aggregator for node and edge features
        self.agg_N_feats = nn.Sequential(nn.Linear(self.hidden_dim*self.num_heads, self.hidden_dim*self.num_heads, bias=True), nn.GELU())
        self.agg_E_feats = nn.Sequential(nn.Linear(self.hidden_dim*self.num_heads, self.hidden_dim*self.num_heads, bias=True), nn.GELU())


    def forward(self, graph):
        nfeats = graph.ndata['feat']
        efeats = graph.edata['feat']
        
        # First layer
        nfeats, efeats = self.conv1(graph, nfeats, efeats)
        # Reshape multi-head features correctly
        if len(nfeats.shape) == 3:  # Multi-head format [num_nodes, num_heads, features]
            nfeats = nfeats.view(graph.number_of_nodes(), -1)  # Flatten to [num_nodes, num_heads * features]
        if len(efeats.shape) == 3:  # Multi-head format [num_edges, num_heads, features]
            efeats = efeats.view(graph.number_of_edges(), -1)  # Flatten to [num_edges, num_heads * features]

        # Update graph with new features
        graph.ndata['h'] = nfeats
        # Store edge features
        graph.edata['f'] = efeats

        # Intermediate layers
        if self.conv_layers is not None:
            for conv in self.conv_layers:
                nfeats, efeats = conv(graph, nfeats, efeats)
                # Reshape multi-head features correctly
                if len(nfeats.shape) == 3:  # Multi-head format [num_nodes, num_heads, features]
                    nfeats = nfeats.view(graph.number_of_nodes(), -1)  # Flatten to [num_nodes, num_heads * features]
                if len(efeats.shape) == 3:  # Multi-head format [num_edges, num_heads, features]
                    efeats = efeats.view(graph.number_of_edges(), -1)  # Flatten to [num_edges, num_heads * features]
        # Aggregate features
        G_node_feats = self.agg_N_feats(nfeats)
        G_edge_feats = self.agg_E_feats(efeats)

        individual_graphs = dgl.unbatch(graph)

        # Initialize a list to store the global features for each graph
        G_node_feats,G_edge_feats = [],[]

        # Iterate through the individual graphs
        for i, graph in enumerate(individual_graphs):
           
            # Calculate the sum of the node features (assuming node features are stored in 'h')
            global_node_feature = graph.ndata['h'].sum(dim=0)
            global_edge_feature = graph.edata['f'].sum(dim=0)
            
            G_node_feats.append(global_node_feature)
            G_edge_feats.append(global_edge_feature)

        G_node_feats = torch.stack(G_node_feats)
        G_edge_feats = torch.stack(G_edge_feats)

        if self.mixing_method == "concat":
            fp = torch.cat([G_node_feats, G_edge_feats], dim=1)
        else:
            raise ValueError(f"Invalid mixing method: {self.mixing_method}")
        return fp

class EGAT_BACKBONE(torch.nn.Module):
    def __init__(self, in_node_feats: int, in_edge_feats: int, 
                 hidden_dim: int,
                 out_node_feats: int, out_edge_feats: int, 
                 num_heads: int,
                 num_layers: int,
                 aggregator: str = "sum",
                 mixing_method: str = "concat"):
        super(EGAT_BACKBONE, self).__init__()
        self.in_node_feats = in_node_feats
        self.in_edge_feats = in_edge_feats
        self.out_node_feats = out_node_feats
        self.out_edge_feats = out_edge_feats
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.aggregator = aggregator
        self.mixing_method = mixing_method
        self.hidden_dim = hidden_dim

        # Create the first layer
        self.conv1 = EGATConv(in_node_feats=self.in_node_feats, in_edge_feats=self.in_edge_feats, 
                              out_node_feats=self.hidden_dim, out_edge_feats=self.hidden_dim,
                               num_heads=self.num_heads)
        
        # Create the intermediate layers
        if num_layers > 1:
            self.conv_layers = nn.ModuleList([EGATConv(in_node_feats=self.hidden_dim*self.num_heads, in_edge_feats=self.hidden_dim*self.num_heads, 
                              out_node_feats=self.hidden_dim, out_edge_feats=self.hidden_dim, 
                              num_heads=self.num_heads) for _ in range(num_layers-1)])
        else:
            self.conv_layers = None
        # Create the aggregator for node and edge features
        self.agg_N_feats = nn.Sequential(nn.Linear(self.hidden_dim*self.num_heads, self.hidden_dim*self.num_heads, bias=True), nn.GELU())
        self.agg_E_feats = nn.Sequential(nn.Linear(self.hidden_dim*self.num_heads, self.hidden_dim*self.num_heads, bias=True), nn.GELU())


    def forward(self, graph):
        nfeats = graph.ndata['feat']
        efeats = graph.edata['feat']
        
        # First layer
        nfeats_new, efeats_new = self.conv1(graph, nfeats, efeats)
        # Reshape multi-head features correctly
        if len(nfeats_new.shape) == 3:  # Multi-head format [num_nodes, num_heads, features]
            nfeats_new = nfeats_new.view(graph.number_of_nodes(), -1)  # Flatten to [num_nodes, num_heads * features]
        if len(efeats_new.shape) == 3:  # Multi-head format [num_edges, num_heads, features]
            efeats_new = efeats_new.view(graph.number_of_edges(), -1)  # Flatten to [num_edges, num_heads * features]

        # Store first layer output for potential residual connection
        nfeats = nfeats_new
        efeats = efeats_new

        # Update graph with new features
        graph.ndata['h'] = nfeats
        # Store edge features
        graph.edata['f'] = efeats

        # Intermediate layers with residual connections
        if self.conv_layers is not None:
            for conv in self.conv_layers:
                # Store previous layer output for residual connection
                nfeats_prev = nfeats
                efeats_prev = efeats
                
                # Forward through current layer
                nfeats_new, efeats_new = conv(graph, nfeats, efeats)
                # Reshape multi-head features correctly
                if len(nfeats_new.shape) == 3:  # Multi-head format [num_nodes, num_heads, features]
                    nfeats_new = nfeats_new.view(graph.number_of_nodes(), -1)  # Flatten to [num_nodes, num_heads * features]
                if len(efeats_new.shape) == 3:  # Multi-head format [num_edges, num_heads, features]
                    efeats_new = efeats_new.view(graph.number_of_edges(), -1)  # Flatten to [num_edges, num_heads * features]
                
                # Add residual connection (dimensions match: both are hidden_dim * num_heads)
                nfeats = nfeats_new + nfeats_prev
                efeats = efeats_new + efeats_prev
                
                # Update graph with new features
                graph.ndata['h'] = nfeats
                graph.edata['f'] = efeats
                
        return nfeats, efeats
        

