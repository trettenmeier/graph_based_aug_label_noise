import os
import sys
import random
import logging

import numpy as np
import pandas as pd

parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from consistency_check.create_data import generate_integer_normal_distribution, create_negative_pairs, \
    create_positive_pairs

random.seed(123)

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def populate_dict(source_dict, new_dict, n_unique, alpha, beta):
    all_items = [(key, item) for key, items in source_dict.items() for item in items]
    total_unique_items = len(all_items)

    # Check if n_unique is feasible
    if n_unique > total_unique_items:
        raise ValueError("n_unique is larger than the total number of unique items in the source dictionary.")

    unique_elements = set()
    keys = list(source_dict.keys())

    while len(unique_elements) < n_unique:
        # Sample from beta distribution to choose a key
        key_index = int(np.random.beta(alpha, beta) * (len(keys) - 1))
        key = keys[key_index]

        # Choose an element from the selected key
        if source_dict[key]:
            random.shuffle(source_dict[key])
            element = source_dict[key].pop(0)
            if element not in unique_elements:
                unique_elements.add(element)
                new_dict[key].append(element)

    return new_dict


def make_data_from_real_data(desired_pairs: int, desired_imbalance_ratio: float, desired_average_item_frequency: int,
                             std_dev_amount_of_items: int, alpha, beta):
    """
    std_dev_amount_of_items means that if we have a given average frequency, the items can have the same amount (=the
    average frequency) or they can be distributed differently. we use a standard distribution of integers to simulate this.
    """
    # get a dataset
    # https://www.kaggle.com/datasets/rmisra/news-category-dataset
    dataset = pd.read_json("News_Category_Dataset_v3.json", lines=True)

    dataset["label"] = dataset.category
    dataset["data"] = dataset.apply(lambda x: " ".join([x["headline"], x["short_description"]]), axis=1)
    dataset_table = dataset.groupby("label")["data"].apply(list).to_dict()

    desired_average_item_frequency = int(desired_average_item_frequency)

    # calculate how many negative and positive datapoints are needed
    desired_positives = int(round(desired_pairs / (1 + desired_imbalance_ratio)))
    desired_negatives = desired_pairs - desired_positives

    # calculate how many unique items are needed (without generating duplicate pairs)
    n_unique = int((desired_pairs * 2) / desired_average_item_frequency)

    # table holds the information of which item belongs to which class
    table = {key: [] for key in dataset_table.keys()}

    table = populate_dict(dataset_table, table, n_unique, alpha, beta)

    # multiply items to get the correct frequency
    for key, value in table.items():
        table[key] = value * generate_integer_normal_distribution(
            mean=desired_average_item_frequency,
            std=std_dev_amount_of_items
        )

    dataset = []
    # create positive class
    table, positive_pairs = create_positive_pairs(table, desired_positives)
    dataset.extend([(i[0], i[1], 1) for i in positive_pairs])

    # create negative class with the rest
    # negative_pairs = pop_pairs_from_longest_lists(table)
    negative_pairs = create_negative_pairs(table, desired_negatives)
    dataset.extend([(i[0], i[1], 0) for i in negative_pairs])

    random.shuffle(dataset)

    df = pd.DataFrame({
        "left": [i[0] for i in dataset],
        "right": [i[1] for i in dataset],
        "label": [i[2] for i in dataset],
    })
    df.head()
    df = df.astype(str)
    df["sum_hashes"] = df.apply(lambda x: hash(x["left"]) + hash(x["right"]), axis=1)
    df = df.drop_duplicates(subset="sum_hashes")
    df.drop(columns="sum_hashes", inplace=True)

    n_negatives = len(df[df.label == 0])
    n_positives = len(df[df.label == 1])

    df["label"] = df["label"].astype(int)

    params = {
        "n_unique": n_unique,
        "amount_of_unique_items_per_class": round(n_unique / len(table), 1),
        "positives": n_positives,
        "negatives": n_negatives,
        "dataset_size": len(df),
        "desired_positives": desired_positives,
        "desired_negatives": desired_negatives,
        "desired_imbalance_ratio": desired_imbalance_ratio,
        "desired_pairs": desired_pairs,
        "desired_average_item_frequency": desired_average_item_frequency,
        "std_dev_amount_of_items": std_dev_amount_of_items,
    }

    return df, params


def flip_labels(df, num_flips, label_col='label'):
    """
    # now lets add some label noise:
    """
    # Create a new column to store the original labels
    df['original_label'] = df[label_col]

    # Randomly select indices to flip
    indices_to_flip = np.random.choice(df.index, size=num_flips, replace=False)

    # Flip the labels
    df.loc[indices_to_flip, label_col] = 1 - df.loc[indices_to_flip, label_col]

    return df
