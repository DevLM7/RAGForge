"""Requires a running Ollama service and an installed model supplied as an argument."""

import argparse
import json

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
    response = pipeline.query("How much charge is reserved for emergency lighting?")
    print(json.dumps(response.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
