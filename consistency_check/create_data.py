import random
import logging
from collections import defaultdict
from itertools import combinations

import pandas as pd
import numpy as np
from scipy.stats import beta

logger = logging.getLogger(__name__)


def get_entity():
    if not hasattr(get_entity, "counter"):
        get_entity.counter = 0
    get_entity.counter += 1
    return get_entity.counter


def create_positive_pairs(table, max_pairs):
    def generate_pairs_from_list(lst, seen_pairs):
        for i in range(len(lst) - 1):
            for j in range(i + 1, len(lst)):
                if lst[i] != lst[j] and (lst[i], lst[j]) not in seen_pairs and (lst[j], lst[i]) not in seen_pairs:
                    seen_pairs.add((lst[i], lst[j]))
                    return (lst.pop(i), lst.pop(j - 1)), lst
        return None, lst

    all_pairs = []
    seen_pairs = set()
    remaining_pairs = max_pairs
    keys = list(table.keys())

    while remaining_pairs > 0:
        initial_remaining_pairs = remaining_pairs
        for key in keys:
            if remaining_pairs <= 0:
                break
            if table[key]:
                pair, table[key] = generate_pairs_from_list(table[key], seen_pairs)
                if pair:
                    all_pairs.append(pair)
                    remaining_pairs -= 1

        # Check if no new pairs were added in the last round
        if initial_remaining_pairs == remaining_pairs:
            break

    return table, all_pairs


def create_negative_pairs(table, max_pairs):
    # Flatten the dictionary into a list of (key, value) tuples
    elements = [(key, value) for key, values in table.items() for value in values]

    # Create a dictionary to keep track of the count of each element
    element_count = defaultdict(int)
    for key, value in elements:
        element_count[(key, value)] += 1

    all_pairs = []
    seen_pairs = set()
    remaining_pairs = max_pairs

    while remaining_pairs > 0:
        new_pair = False

        random.shuffle(elements)
        for (key1, value1), (key2, value2) in combinations(elements, 2):
            if key1 != key2 and (value1, value2) not in seen_pairs and (value2, value1) not in seen_pairs:
                all_pairs.append((value1, value2))
                seen_pairs.add((value1, value2))
                element_count[(key1, value1)] -= 1
                element_count[(key2, value2)] -= 1
                elements.remove((key1, value1))
                elements.remove((key2, value2))
                remaining_pairs -= 1
                new_pair = True
                break

        if not new_pair:
            break

    # Create the final dictionary of remaining elements
    remaining_elements = defaultdict(list)
    for (key, value), count in element_count.items():
        remaining_elements[key].extend([value] * count)

    return all_pairs


def distribute_items_to_classes(table, item_list, skew_factor):
    # Distribute items to table based on Beta distribution
    num_keys = len(table)

    # Generate Beta distribution indices
    beta_dist_indices = beta.rvs(skew_factor, skew_factor, size=len(item_list))

    # Scale to the range [0, num_keys)
    scaled_indices = beta_dist_indices * num_keys

    # Convert to integer indices
    integer_indices = np.clip(scaled_indices, 0, num_keys - 1).astype(int)

    for index, item in zip(integer_indices, item_list):
        key = list(table.keys())[index]
        table[key].append(item)

    return table


def generate_integer_normal_distribution(mean, std):
    # Generate continuous normal distribution values
    continuous_values = np.random.normal(mean, std, 1)
    # Round to the nearest integers
    integer_values = np.round(continuous_values).astype(int)
    return max(1, integer_values[0])


def make_data(desired_pairs: int, desired_imbalance_ratio: float, desired_average_item_frequency: int, skew_factor: int,
              std_dev_amount_of_items: int):
    """
    skew factor means how the amount of unique items are distributed over the classes. do we have the same amount of
    unique items spread across all classes (=value 0) or are they very concentrated on a few classes with only 1
    item in the others (=value 5).

    std_dev_amount_of_items means that if we have a given average frequency, the items can have the same amount (=the
    average frequency) or they can be distributed differently. we use a standard distribution of integers to simulate this.

    :param desired_pairs:
    :param desired_imbalance_ratio:
    :param desired_average_item_frequency:
    :param skew_factor:
    :return:
    """
    desired_average_item_frequency = int(desired_average_item_frequency)

    # calculate how many negative and positive datapoints are needed
    desired_positives = int(round(desired_pairs / (1 + desired_imbalance_ratio)))
    desired_negatives = desired_pairs - desired_positives

    # calculate how many unique items are needed (without generating duplicate pairs)
    n_unique = int((desired_pairs * 2) / desired_average_item_frequency)

    # amount of classes (=entities)
    min_classes = int(desired_pairs / 2)
    max_classes = int(desired_pairs * 1.8 / desired_average_item_frequency)
    if min_classes < max_classes:
        amount_of_classes = random.randint(min_classes, max_classes)
    else:
        amount_of_classes = max_classes

    # table holds the information of which item belongs to which class
    table = {key: [] for key in range(1, amount_of_classes + 1)}

    # this is a list of all unique items
    item_list = [get_entity() for _ in range(n_unique)]

    # lets use a beta distribution:
    table = distribute_items_to_classes(table, item_list, skew_factor)

    # multiply items to get the correct frequency
    for key, value in table.items():
        table[key] = value * generate_integer_normal_distribution(mean=desired_average_item_frequency,
                                                                  std=std_dev_amount_of_items)

    dataset = []

    table, positive_pairs = create_positive_pairs(table, desired_positives)
    dataset.extend([(i[0], i[1], 1) for i in positive_pairs])

    # create negative class with the rest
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

    df["label"] = df["label"].astype(int)

    n_negatives = len(df[df.label == 0])
    n_positives = len(df[df.label == 1])

    params = {
        "amount_of_classes": amount_of_classes,
        "n_unique": n_unique,
        "amount of unique items per class": round(n_unique / amount_of_classes, 1),
        "positives": n_positives,
        "negatives": n_negatives,
        "dataset_size": len(df),
        "desired_positives": desired_positives,
        "desired_negatives": desired_negatives,
        "desired_imbalance_ratio": desired_imbalance_ratio,
        "desired_pairs": desired_pairs,
        "desired_average_item_frequency": desired_average_item_frequency,
        "skew_factor": skew_factor,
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
