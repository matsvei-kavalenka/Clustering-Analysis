from services.pipeline_service import execute_clustering_workflow


def main() -> None:
	data_path = "data/data.csv"
	output_dir ="output"

	metrics_df = execute_clustering_workflow(data_path, output_dir, max_rows=5000)
	print(f"Completed clustering workflow with {len(metrics_df)} runs.")
	print(f"Artifacts saved in: {output_dir}")


if __name__ == "__main__":
	main()
