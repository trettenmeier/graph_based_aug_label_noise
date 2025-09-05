import logging
import random
from typing import List, Union, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import hashlib


class GraphAugmentation:
    def __init__(self, df: pd.DataFrame, cols_left: list, cols_right: list, label: str):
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
        self.df_with_inconsistencies_marked = None

    def create_graph(self, df):
        pos_graph = nx.Graph()
        neg_graph = nx.Graph()

        table = {}
        pos_edges = []
        neg_edges = []
        all_edges = []
        all_nodes = []

        logging.info("Setting up the graph")
        for _, row in df.iterrows():

            left = row[self.cols_left].values.tolist()
            right = row[self.cols_right].values.tolist()
            left = " ".join([str(i) for i in left if i is not None and i != np.nan and i.lower() != "null"])
            right = " ".join([str(i) for i in right if i is not None and i != np.nan and i.lower() != "null"])

            left = left.strip()
            right = right.strip()

            hashed_left = hashlib.md5(left.encode()).hexdigest()[:12]
            hashed_right = hashlib.md5(right.encode()).hexdigest()[:12]

            pos_graph.add_node(hashed_left)
            pos_graph.add_node(hashed_right)
            neg_graph.add_node(hashed_left)
            neg_graph.add_node(hashed_right)
            all_nodes.append(hashed_left)
            all_nodes.append(hashed_right)

            self.original_dataset_structure.append(
                (hashed_left, hashed_right, row.label)
            )

            if row.label == 1:
                pos_edges.append((hashed_left, hashed_right))
            else:
                neg_edges.append((hashed_left, hashed_right))

            self.G.add_edge(hashed_left, hashed_right, label=row.label)
            all_edges.append((hashed_left, hashed_right))
            table[hashed_left] = left
            table[hashed_right] = right

        pos_graph.add_edges_from(pos_edges)
        neg_graph.add_edges_from(neg_edges)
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
        # extended_connected = list(extended_connected)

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

    def get_datapoint_from_table_idx(self, idx):
        item = self.data[idx]
        return item[:1000]  # cap length

    def tokenize(self, left: str, right: str) -> Tuple:
        encoded_dict = self.tokenizer(
            text=left,
            text_pair=right,
            add_special_tokens=True,
            return_attention_mask=False,
            return_tensors="pt",
            max_length=128,
            padding="max_length",
            truncation=True,
        )
        return encoded_dict["input_ids"].squeeze(), encoded_dict["token_type_ids"].squeeze()

    def generate_all_pairs(self) -> list:
        """
        This method generates all possible pairs and filters out duplicates. It also tries to detect inconsistencies that
        indicate label noise and removes them.
        """
        all_pairs = []
        logging.info("Generating all pairs")
        for node in self.all_nodes:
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
        seen_with_label = set()
        clean_list = []

        logging.info("Deduplicating all pairs list")
        for pair in all_pairs:
            temp_set = frozenset({pair[0], pair[1]})
            temp_set_with_label = frozenset({pair[0], pair[1], pair[2]})

            if temp_set in seen:
                if pair[2] == 0 and {pair[0], pair[1], 1} in seen_with_label:
                    self.label_noise_set.add(pair[0])
                    self.label_noise_set.add(pair[1])
                    self.inconsistent_label_pairs.append({pair[0], pair[1]})

                if pair[2] == 1 and {pair[0], pair[1], 0} in seen_with_label:
                    self.label_noise_set.add(pair[0])
                    self.label_noise_set.add(pair[1])
                    self.inconsistent_label_pairs.append({pair[0], pair[1]})
                continue
            else:
                seen.add(temp_set)
                clean_list.append(pair)
                seen_with_label.add(temp_set_with_label)

        # stats
        positive = len([i for i in clean_list if i[2] == 1])
        negative = len([i for i in clean_list if i[2] == 0])
        logging.info(f"After deduplicating: {len(clean_list)} pairs ({positive} positive and {negative} negative)")

        # remove identified label noise
        clean_list = [i for i in clean_list if i[0] not in self.label_noise_set and i[1] not in self.label_noise_set]
        logging.info(
            f"Label noise removal: Removed {len(self.label_noise_set)} data points. Final data points: {len(clean_list)}")

        return clean_list

    def all_pairs_dataloader_for_initial_training(self):
        batch_size = 32

        # remove label noise as detected by consistency check
        dataset = [i for i in self.original_dataset_structure if
                   i[0] not in self.label_noise_set and i[1] not in self.label_noise_set]
        logging.info(
            f"Removed {len(self.original_dataset_structure) - len(dataset)} data points. {len(dataset)} datapoints to train on.")

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i: i + batch_size]

            input_ids, token_type_ids, labels = self.construct_data_points(batch)
            yield {"input_ids": input_ids, "token_type_ids": token_type_ids, "labels": labels}

    def all_pairs_dataloader(self):
        batch_size = 32

        for i in range(0, len(self.all_pairs), batch_size):
            yield self.all_pairs[i: i + batch_size]

    def construct_data_points(self, batch):
        input_ids = []
        token_type_ids = []
        labels = []

        for left_index, right_index, label in batch:
            current_input_ids, current_token_type_ids = self.construct_single_data_point(left_index, right_index)
            input_ids.append(current_input_ids)
            token_type_ids.append(current_token_type_ids)
            labels.append(label)

        input_ids = torch.stack(input_ids)
        token_type_ids = torch.stack(token_type_ids)
        labels = torch.tensor(labels)

        return input_ids, token_type_ids, labels

    def construct_single_data_point(self, left_index, right_index):
        left = self.get_datapoint_from_table_idx(left_index)
        right = self.get_datapoint_from_table_idx(right_index)
        input_ids, token_type_ids = self.tokenize(left, right)
        return input_ids, token_type_ids

    def batch_iterable(self, iterable):
        batch_size = 32

        for i in range(0, len(iterable), batch_size):
            yield iterable[i: i + batch_size]

    @staticmethod
    def find_label_noise_with_loss(list_with_hardness: list, threshold: int, min_degree_to_consider: int) -> set:
        G = nx.Graph()
        all_nodes_to_add = [(i[0], i[1], i[3]) for i in list_with_hardness]
        G.add_weighted_edges_from(all_nodes_to_add)

        # Calculate the average weight of all edges in the graph
        total_weight = sum(w["weight"] for u, v, w in G.edges(data=True))
        avg_weight = total_weight / G.number_of_edges()

        # Identify nodes with degrees larger than 2
        nodes_over_min_degree = [node for node, degree in dict(G.degree()).items() if degree >= min_degree_to_consider]

        # Calculate the average weight of edges incident to each node
        significant_nodes = []
        for node in nodes_over_min_degree:
            incident_edges = G.edges(node, data=True)
            total_weight_incident = sum(w["weight"] for u, v, w in incident_edges)
            avg_weight_incident = total_weight_incident / len(incident_edges)
            if avg_weight_incident > avg_weight * threshold:
                significant_nodes.append(node)

        return set(significant_nodes)

    def find_inconsistencies_in_original_data(self):
        """
        For isolated experiment
        """

        def hash_left(x):
            left = x[self.cols_left].values.tolist()
            left = " ".join([str(i) for i in left if i is not None and i != np.nan and i.lower() != "null"])
            left = left.strip()
            hashed_left = hashlib.md5(left.encode()).hexdigest()[:12]
            return hashed_left

        def hash_right(x):
            right = x[self.cols_right].values.tolist()
            right = " ".join([str(i) for i in right if i is not None and i != np.nan and i.lower() != "null"])
            right = right.strip()
            hashed_right = hashlib.md5(right.encode()).hexdigest()[:12] 
            return hashed_right

        def find_noise_as_in_paper(x):
            """
            Approach: Mark as label noise if at least one data point is in
            """
            if x["left_hash"] in self.label_noise_set or x["right_hash"] in self.label_noise_set:
                return 1
            return 0

        self.df["left_hash"] = self.df.apply(hash_left, axis=1)
        self.df["right_hash"] = self.df.apply(hash_right, axis=1)

        self.df["label_noise"] = self.df.apply(find_noise_as_in_paper, axis=1)

        return self.df

    def get_number_of_cycles(self):
        cycles = nx.cycle_basis(self.G)
        return len(cycles)

    def get_avg_size_of_cycles(self):
        cycles = nx.cycle_basis(self.G)
        if cycles:
            avg = round(sum([len(i) for i in cycles]) / len(cycles), 1)
        else:
            avg = 1
        return avg

    def find_inconsistent_cycles(self):
        cycles = nx.cycle_basis(self.G)

        # Check each cycle for the criteria
        inconsistent_cycles = []
        for cycle in cycles:
            cycle_edges = [(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))]
            labels = [self.G[u][v]['label'] for u, v in cycle_edges]

            # Check criteria: at least one edge with label 1, at most one edge with label 0
            if labels.count(1) >= 1 and labels.count(0) == 1:
                inconsistent_cycles.append(cycle)

        # now we need the pairs that occur with both labels in the original dataset
        seen_with_label = set()
        for pair in self.original_dataset_structure:
            temp_set_with_label = frozenset({pair[0], pair[1], pair[2]})

            if pair[2] == 0 and {pair[0], pair[1], 1} in seen_with_label:
                inconsistent_cycles.append([pair[0], pair[1]])

            elif pair[2] == 1 and {pair[0], pair[1], 0} in seen_with_label:
                inconsistent_cycles.append([pair[0], pair[1]])
            else:
                seen_with_label.add(temp_set_with_label)

        return inconsistent_cycles

    def visualize_subgraph_with_colors(self, nodes, save=False):
        # Step 1: Subgraph Creation
        subgraph = self.G.subgraph(nodes)

        # Step 2: Edge Coloring
        edge_colors = ['green' if subgraph[u][v]["label"] == 1 else 'red' for u, v in subgraph.edges]

        # Step 3: Graph Visualization
        pos = nx.spring_layout(subgraph)
        plt.figure(figsize=(7, 5))

        nx.draw_networkx_nodes(subgraph, pos, node_color='skyblue', node_size=400)
        nx.draw_networkx_edges(subgraph, pos, edge_color=edge_colors, width=2)
        nx.draw_networkx_labels(subgraph, pos, font_size=10, font_color='black')
        plt.axis("off")
        if save:
            plt.savefig("inconsistent_cycle_mp_l.svg")
        plt.show()

    def get_raw_data_from_node_list(self, nodes: list) -> pd.DataFrame:
        if not self.df_with_inconsistencies_marked:
            self.df_with_inconsistencies_marked = self.find_inconsistencies_in_original_data()

        df = self.df_with_inconsistencies_marked
        return df[(df.left_hash.isin(nodes)) & (df.right_hash.isin(nodes))].copy(deep=True)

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
