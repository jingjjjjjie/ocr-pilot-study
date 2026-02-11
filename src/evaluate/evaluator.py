import json
from jiwer import cer as jiwer_cer


class MetricsEvaluator:
    CLASSIFICATION_FIELDS = {"am_pm", "ncb", "gap", "pi"}

    def __init__(self):
        pass

    @staticmethod
    def normalize(text): # normalize integer and booleans to text
        if text is None:
            return ""
        return str(text).lower().strip()

    @staticmethod
    def cer(ground_truth, prediction):
        if not ground_truth:
            return 0.0 if not prediction else 100.0
        return jiwer_cer(ground_truth, prediction) * 100  # jiwer returns 0-1, convert to percentage

    @staticmethod
    def classification_accuracy(gt, pred): # only true/false (1 or 0) for classification tasks
        return int(gt == pred)

    def calculate_field_scores(self, gt_json, pred_json):
        results = {}

        for key, gt_item in gt_json.items(): # check if the predicted key matches the ground truth keys
            if key not in pred_json:
                print(f"{key} no in predicted json")
                continue

            gt_val = gt_item["value"]
            pred_val = pred_json[key]["value"]

            if key in self.CLASSIFICATION_FIELDS:
                results[key] = {
                    "type": "classification",
                    "accuracy": self.classification_accuracy(gt_val, pred_val)
                }
            else:
                ground_truth = self.normalize(gt_val)
                prediction = self.normalize(pred_val)
                results[key] = {
                    "type": "cer",
                    "cer_percent": round(self.cer(ground_truth, prediction), 2)
                }
        return results

    def calculate_overall_cer(self, gt_json, pred_json):
        total_chars = 0
        total_errors = 0.0

        for key, gt_item in gt_json.items():
            if key not in pred_json:
                continue

            if key in self.CLASSIFICATION_FIELDS:
                continue

            ground_truth = self.normalize(gt_item["value"])
            prediction = self.normalize(pred_json[key]["value"])

            if not ground_truth:
                continue

            cer_pct = self.cer(ground_truth, prediction)
            total_chars += len(ground_truth)
            total_errors += (cer_pct / 100.0) * len(ground_truth)

        if total_chars == 0:
            return 0.0

        return round((total_errors / total_chars) * 100, 2)

    def calculate_classification_accuracy(self, gt_json, pred_json):
        correct = 0
        total = 0

        for key in self.CLASSIFICATION_FIELDS:
            if key in gt_json and key in pred_json:
                total += 1
                correct += int(gt_json[key]["value"] == pred_json[key]["value"])

        if total == 0:
            return None

        return round(correct / total, 3)

    def calculate_overall_scores(self, gt_json, pred_json):
        return {
            "overall_cer_percent": self.calculate_overall_cer(gt_json, pred_json),
            "classification_accuracy": self.calculate_classification_accuracy(gt_json, pred_json)
        }

    def evaluate(self, gt_json, pred_json):
        return {
            "field_scores": self.calculate_field_scores(gt_json, pred_json),
            "overall_scores": self.calculate_overall_scores(gt_json, pred_json)
        }

if __name__ == "__main__":
    pass