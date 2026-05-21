import torch


def main() -> None:
    # Minimal entry point; expand with data loading and training as needed.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")


if __name__ == "__main__":
    main()
