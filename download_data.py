"""Download the source data, rebuild the dataset, and rerun the leakage audit."""


def main() -> None:
    from src.data_collection import main as collect_dataset
    from src.leakage_audit import run_audit

    collect_dataset()
    report = run_audit()
    print(
        "Rebuild complete: "
        f"{report['deduplicated_rows']} audited rows; "
        f"model saved to reports/reduced_feature_model.joblib"
    )


if __name__ == "__main__":
    main()
