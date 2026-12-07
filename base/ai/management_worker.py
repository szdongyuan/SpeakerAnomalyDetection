"""Spawn-safe offline model jobs, separate from the production analysis workers."""

import traceback

from base.ai.ai_model_contract import AiCancelled
from base.ai.model_service import AiModelService


def run_management_job(connection, cancel, settings, action, payload):
    def send(kind, value):
        connection.send((kind, value))

    try:
        service = AiModelService(**settings)
        if action == "import":
            value = service.import_package(payload["source"], cancel, lambda message: send("progress", message))
        elif action == "evaluate":
            from base.ai.evaluation import evaluate
            value = evaluate(service, payload["model_id"], payload["samples"], cancel, lambda row: send("progress", row))
        elif action == "delete":
            value = service.delete_model(payload["model_id"])
        else:
            raise ValueError(f"Unknown model management action: {action}")
        send("finished", value)
    except AiCancelled:
        send("cancelled", None)
    except Exception as error:
        # Process boundary: expose failure, never turn it into an empty success.
        send("failed", {"stage": getattr(error, "stage", action), "message": str(error), "traceback": traceback.format_exc()})
    finally:
        connection.close()
