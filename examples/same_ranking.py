"""A monotonic probability transform preserves ranking, not log loss."""
from math import isclose, log, log1p


def order(probabilities):
    return sorted(range(len(probabilities)), key=lambda i: -probabilities[i])


def log_loss(labels, predictions):
    return -sum(log(p) if y else log1p(-p)
                for y, p in zip(labels, predictions)) / len(labels)


def main():
    # Artificial labels and probabilities. Nothing is estimated here.
    y = [1, 0, 1, 0, 0, 0]
    p = [.85, .55, .52, .40, .20, .10]
    q = [value**3 for value in p]
    assert order(p) == order(q)
    top = order(p)[:3]
    caught = sum(y[i] for i in top)
    l1, l2 = log_loss(y, p), log_loss(y, q)
    assert caught == 2 and not isclose(l1, l2)
    print(f"Same ordering and top-three capture: {caught}/{sum(y)} events")
    print(f"Synthetic log loss: {l1:.4f} before, {l2:.4f} after cubing")


if __name__ == "__main__":
    main()
