
import argparse, json
from explainable_test_prioritizer.modeling import train_model
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--model-dir", default="models")
args = parser.parse_args()
artifacts = train_model(args.data, model_dir=args.model_dir)
print(json.dumps({"metrics": artifacts.metrics, "model_path": str(artifacts.model_path)}, indent=2))
