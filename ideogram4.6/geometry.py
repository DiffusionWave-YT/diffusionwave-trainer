import random

NATIVE = "native-strict-v1"


def bucket_size(original, reference=False):
    unit = 32 if reference else 16
    if len(original) != 2 or any(type(d) is not int or d <= 0 or d % unit for d in original):
        raise ValueError(f"Expected dimensions divisible by {unit}, got {original}")
    return tuple(original)


def bucket_key(row):
    sizes = [row["source_size"], *row["ref_sizes"]]
    if len(sizes) != 1 + len(row["refs"]):
        raise ValueError("Invalid number of reference sizes")
    return tuple(bucket_size(dims, reference=i > 0) for i, dims in enumerate(sizes))


def epoch_order(count, groups, seed):
    rng = random.Random(seed)
    if not groups:
        order = list(range(count))
        rng.shuffle(order)
        return order
    buckets = list(groups.values())
    rng.shuffle(buckets)
    order = []
    for indices in buckets:
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        order.extend(shuffled)
    return order
