"""Bounded, ordered work on shared NumPy buffers during feature extraction."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def bounded_map(function, items, workers):
    """Consume results in input order, limiting submitted jobs and buffered results."""
    if workers <= 1:
        yield from map(function, items)
        return
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="deer-features") as executor:
        pending = deque(executor.submit(function, item) for item in islice(items, workers))
        try:
            while pending:
                yield pending.popleft().result()
                for item in islice(items, 1):
                    pending.append(executor.submit(function, item))
        finally:
            for future in pending:
                future.cancel()


def feature_budgets(requested, longest_run):
    """Divide at most half the available memory between run and window scratch.

    The largest context run may allocate a padded moment tree, input vectors,
    intermediate filters and metadata. An independent window job also gathers
    dense work arrays. These estimates govern *additional* concurrency; the
    original single-run path must always remain available.
    """
    try:
        import psutil
        headroom = int(psutil.virtual_memory().available) // 2
    except (ImportError, OSError):
        headroom = 1024**3
    per_worker = 64 * 1024**2
    per_run = max(1, longest_run) * 1024
    workers = max(1, min(requested, headroom // (2 * per_worker)))
    runs = max(1, min(workers, headroom // (2 * per_run)))
    return workers, runs
