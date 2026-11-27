"""A failed absolute floor or a material paired drop blocks the candidate."""


def violations(candidate, baseline, policy):
    if (
        candidate["dataset_hash"] != baseline["dataset_hash"]
        or candidate["config_hash"] != baseline["config_hash"]
    ):
        raise ValueError(
            "The gate requires identical dataset and scoring configuration"
        )
    if candidate["judge_model"] != baseline["judge_model"]:
        raise ValueError("Rescore both systems with the same judge")
    key = policy["metric"]
    measured, previous = candidate["metrics"][key], baseline["metrics"][key]
    messages = []
    if measured < policy["minimum"]:
        messages.append(f"{key} {measured:.3f} below floor {policy['minimum']:.3f}")
    if previous - measured > policy["max_drop"] + 1e-12:
        messages.append(f"{key} dropped from {previous:.3f} to {measured:.3f}")
    return messages
