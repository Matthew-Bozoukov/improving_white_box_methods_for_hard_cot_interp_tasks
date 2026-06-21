def main():
    print(
        "Task 1 probe tools:\n"
        "  uv run extract-task1-activations --help\n"
        "  uv run train-task1-probes --help\n"
        "  uv run eval-task1-probe --help\n"
        "  uv run python eval_id.py --help\n"
        "  uv run python eval_ood.py --help\n\n"
        "Implemented probes: linear_mean_last_5, mlp_last_token, multimax, "
        "max_rolling_means_attention."
    )


if __name__ == "__main__":
    main()
