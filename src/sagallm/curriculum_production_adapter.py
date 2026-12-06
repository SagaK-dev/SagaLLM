"""Production boundary for M2.7-f4-e: deny before any input access.

The existing runtime guard supports synthetic contracts only. The future
production adapter must be separately reviewed against a real scoped grant;
this module deliberately does not implement an allow path or load weights.
"""
class TrainingNotAuthorized(PermissionError):
    pass


def run_production_curriculum(*, contract_path, checkpoint_path, dataset_path,
                              profile_path, grant_path, output_path):
    """Fail closed even if every supplied path exists or claims approval."""
    raise TrainingNotAuthorized(
        "Curriculum production adapter NOT_AUTHORIZED: no trusted grant mechanism")


def production_status():
    return {"status":"DENY_ONLY","training_admission":"NOT_AUTHORIZED",
            "production_adapter_verified":"NOT_ESTABLISHED",
            "checkpoint_accessed":False,"dataset_accessed":False,
            "optimizer_updates":0,"output_written":False}
