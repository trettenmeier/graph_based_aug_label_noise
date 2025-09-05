import logging
import random
from typing import List, Union, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


class GraphAugmentation:
    def __init__(self, df: pd.DataFrame, cols_left: list, cols_right: list, label: str, with_tqdm=False):
        self.with_tqdm = with_tqdm
        self.df = df
        self.cols_left = cols_left
        self.cols_right = cols_right
        self.label = label

        self.original_dataset_structure = []
        self.label_noise_set = set()
        self.inconsistent_label_pairs = []

        self.G = nx.Graph()
        self.node_list = []
        self.pos_graph, self.neg_graph, self.data, self.all_nodes = self.create_graph(df)

        self.all_pairs = self.generate_all_pairs()

    def create_graph(self, df):
        pos_graph = nx.Graph()
        neg_graph = nx.Graph()

        table = {}
        pos_edges = []
        neg_edges = []
        all_nodes = []
        all_edges = []

        logging.info("Setting up the graph")
        if self.with_tqdm:
            iterator = tqdm(df.iterrows(), total=df.shape[0])
        else:
            iterator = df.iterrows()

        for _, row in iterator:

            left = row[self.cols_left].values.tolist()
            right = row[self.cols_right].values.tolist()
            left = " ".join([str(i) for i in left if i is not None and i != np.nan and i.lower() != "null"])
            right = " ".join([str(i) for i in right if i is not None and i != np.nan and i.lower() != "null"])

            left = left.strip()
            right = right.strip()

            hashed_left = hash(left)
            hashed_right = hash(right)

            pos_graph.add_node(hashed_left)
            pos_graph.add_node(hashed_right)
            neg_graph.add_node(hashed_left)
            neg_graph.add_node(hashed_right)
            all_nodes.append(hashed_left)
            all_nodes.append(hashed_right)
            self.G.add_node(hashed_left)
            self.G.add_node(hashed_right)

            self.original_dataset_structure.append(
                (hashed_left, hashed_right, row.label)
            )

            if row.label == 1:
                pos_edges.append((hashed_left, hashed_right))
            else:
                neg_edges.append((hashed_left, hashed_right))

            all_edges.append((hashed_left, hashed_right))

            table[hashed_left] = left
            table[hashed_right] = right

        pos_graph.add_edges_from(pos_edges)
        neg_graph.add_edges_from(neg_edges)
        self.G.add_edges_from(all_edges)
        self.node_list = all_nodes

        return pos_graph, neg_graph, table, list(set(all_nodes))

    def get_positive(self, node_name: int) -> Union[List[int], None]:
        """
        Input: The hash-value of the current node. We are looking for all known positive matches
        """
        pos_connected = list(nx.node_connected_component(self.pos_graph, node_name))

        if len(pos_connected) == 1:  # if the node is not connected we can't find positives for that node
            return None

        random.shuffle(pos_connected)
        return pos_connected

    def get_negative(self, node_name: int) -> Union[List[int], None]:
        """
        Input: The hash value of the current node. We are looking for all known negative matches
        """
        pos_connected = list(nx.node_connected_component(self.pos_graph, node_name))

        # we look for all negatively connected nodes for the nodes in pos_connected. we can only use the neighbors for that
        # and not the subgraph as for a neg. connection: For A-B-C (negatively connected) we don't know anything about the
        # relationship of A-C
        neg_connected = set()
        for node in pos_connected:
            adj_nodes = list(self.neg_graph.neighbors(node))
            neg_connected.update(adj_nodes)

        # we can also use all positive connected nodes of these
        extended_connected = set()
        for node in neg_connected:
            temp_list = list(nx.node_connected_component(self.pos_graph, node))
            extended_connected.update(temp_list)

        # put everything together: this is the list of candidates we can choose neg. samples from
        #extended_connected = list(extended_connected)

        # extended_connected.extend(neg_connected)
        # neg_connected = list(set(neg_connected))
        neg_connected.update(extended_connected)

        if node_name in neg_connected:
            neg_connected.remove(node_name)

        # neg_connected = [i for i in neg_connected if i != node_name]

        # random.shuffle(neg_connected)

        if len(neg_connected) == 0:
            return None

        return list(neg_connected)

    def generate_all_pairs(self) -> 'Tuple':
        """
        This method generates all possible pairs and filters out duplicates. It also tries to detect inconsistencies that
        indicate label noise and removes them.
        """
        all_pairs = []
        logging.info("Generating all pairs")

        if self.with_tqdm:
            iterator = tqdm(self.all_nodes)
        else:
            iterator = self.all_nodes

        for node in iterator:
            positives = self.get_positive(node)
            negatives = self.get_negative(node)

            if positives:
                all_pairs.extend([(node, i, 1) for i in positives if node != i])
            if negatives:
                all_pairs.extend([(node, i, 0) for i in negatives if node != i])

        positive = len([i for i in all_pairs if i[2] == 1])
        negative = len([i for i in all_pairs if i[2] == 0])
        logging.info(f"Generated {len(all_pairs)} pairs ({positive} positive and {negative} negative)")

        return self.deduplicate_all_pairs(all_pairs)

    def deduplicate_all_pairs(self, all_pairs: list) -> list:
        """
        deduplicate but also considering order switching
        """
        seen = set()
        clean_list = []

        logging.info("Deduplicating all pairs list")
        for pair in all_pairs:
            temp_set = frozenset({pair[0], pair[1]})

            if temp_set in seen:
                continue

            seen.add(temp_set)
            clean_list.append(pair)

        # stats
        positive = len([i for i in clean_list if i[2] == 1])
        negative = len([i for i in clean_list if i[2] == 0])

        orig_len = len(self.df)
        if "left" in self.df.columns and "right" in self.df.columns:  # only for synthetic dataset
            self.df["hashed_left"] = self.df.apply(lambda x: hash(x["left"]), axis=1)
            self.df["hashed_right"] = self.df.apply(lambda x: hash(x["right"]), axis=1)
            self.df["sum_hashes"] = self.df.apply(lambda x: x["hashed_left"]+x["hashed_right"], axis=1)

            orig_len = len(self.df.drop_duplicates(subset="sum_hashes"))

        logging.info(f"Original dataframe size: {orig_len} After aug and deduplicating: {len(clean_list)}")

        return positive, negative, len(clean_list)

    def get_number_of_components(self):
        all_edges = nx.number_connected_components(self.G)
        n_components_pos = nx.number_connected_components(self.pos_graph)
        n_components_neg = nx.number_connected_components(self.neg_graph)

        return all_edges, n_components_pos, n_components_neg

    def get_average_size_of_components(self):
        components = nx.connected_components(self.G)
        component_sizes = [len(component) for component in components]
        all_edges_average_size = sum(component_sizes) / len(component_sizes)

        components = nx.connected_components(self.pos_graph)
        component_sizes = [len(component) for component in components]
        pos_average_components_size = sum(component_sizes) / len(component_sizes)

        components = nx.connected_components(self.neg_graph)
        component_sizes = [len(component) for component in components]
        neg_edges_average_size = sum(component_sizes) / len(component_sizes)

        return all_edges_average_size, pos_average_components_size, neg_edges_average_size

    def get_densities(self):
        return nx.density(self.G), nx.density(self.pos_graph), nx.density(self.neg_graph)
