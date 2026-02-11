from evaluator import MetricsEvaluator

evaluator = MetricsEvaluator()

gt = {
    "insured_name": {"value": "Ahmad Firdaus Bin Ali"},
    "email_id": {"value": "frida@gmai"},
    "ncb": {"value": True},
    "am_pm": {"value": "AM"},
}

pred = {
    "insured_name": {"value": "Ahmad Firdaus Bin Ali"},  # exact match
    "email_id": {"value": "frida@gmal"},  # typo
    "ncb": {"value": True},  # correct
    "am_pm": {"value": "PM"},  # wrong
}

results = evaluator.evaluate(gt, pred)

print("Field scores:")
for k, v in results["field_scores"].items():
    print(f"  {k}: {v}")

print("\nOverall scores:")
print(f"  {results['overall_scores']}")
