"""Replay all held-out inputs using the local inference path, including FinBERT."""
from indofin.demo import predict, saved
from indofin.study import load_frame


def main():
    frame, _ = load_frame()
    count = 0
    for row in frame[frame.split == "test"].itertuples():
        decisions = predict(row.headline)
        for name, pred in decisions.items():
            reference = saved()[name]["predictions"][row.id]
            if pred != reference:
                raise ValueError(f"{row.id} {name}: {pred} differs from stored {reference}")
            count += 1
    print(f"Reproduced {count} model outputs on 100 test titles.")


if __name__ == "__main__":
    main()
