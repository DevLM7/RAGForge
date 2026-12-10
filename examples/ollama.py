"""Requires a running Ollama service and an installed model supplied as an argument."""

import argparse

from ragforge import PipelineConfig, RAGPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    config = PipelineConfig.model_validate(
        {"generation": {"provider": "ollama", "model": args.model}}
    )
    pipeline = RAGPipeline(config)
    pipeline.ingest("examples/documents")
    print(
        pipeline.query("How much charge is reserved for emergency lighting?").model_dump_json(
            indent=2
        )
    )


if __name__ == "__main__":
    main()
