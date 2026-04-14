from pathlib import Path
from explainable_test_prioritizer.modeling import train_model, prioritize_tests
from explainable_test_prioritizer.explainability import build_explanations

ROOT = Path(__file__).resolve().parents[1]

def test_train_and_prioritize(tmp_path: Path):
    data_path = ROOT / "data" / "train.csv"
    new_build_path = ROOT / "data" / "new_build.csv"
    model_dir = tmp_path / "models"
    output_dir = tmp_path / "outputs"
    artifacts = train_model(data_path, model_dir=model_dir)
    assert artifacts.metrics["auc"] > 0.75
    ranked, summary = prioritize_tests(new_build_path, model_dir=model_dir, output_dir=output_dir, top_k=20)
    assert len(ranked) == 20
    assert "priority_score" in ranked.columns
    exp = build_explanations(new_build_path, model_dir=model_dir, output_dir=output_dir, top_k=5)
    assert exp["count"] == 5
