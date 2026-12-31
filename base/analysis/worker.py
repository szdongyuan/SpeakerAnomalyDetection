"""Spawn entry point: initialize once, execute tasks serially, then wait again."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .runtime_protocol import (
    PrepareModels, RunTask, StopWorker, WorkerEvent, failed_task, runtime_error,
)


def analysis_worker_main(connection, station_id, generation):
    logger = logging.getLogger(__name__)
    save_executor = None
    models = None

    def emit(kind, task_id=None, payload=None):
        connection.send(WorkerEvent(
            kind, station_id, generation, task_id, payload or {},
        ))

    try:
        # Loading the management module in the parent must not load algorithms.
        from .executor import execute_task

        save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis-csv")
        emit("ready", payload={"pid": os.getpid()})
        while True:
            command = connection.recv()
            if isinstance(command, StopWorker):
                emit("stopped")
                return
            if not isinstance(command, RunTask):
                raise TypeError("Unknown analysis worker command")
            task = command.task
            if task.station_id != station_id:
                raise ValueError("Task station does not match worker station")
            emit("task_started", task.task_id, {"started_at": perf_counter()})
            try:
                preparing = isinstance(task, PrepareModels)
                if models is None and (preparing or any(i.analysis_type == "AI" for i in task.instances)):
                    from base.ai.workbench_inference import StationModels
                    models = StationModels()
                if preparing:
                    models.prepare(task.models, task.model_root)
                    result = {"task_id": task.task_id, "station_id": station_id, "condition_id": "", "error": None}
                else:
                    result = execute_task(
                        task, save_executor=save_executor, ai_models=models,
                        workbench_transport=task.display_instances is not None and not task.stream_item_results,
                        on_judgement_ready=lambda payload: emit("judgement_ready", task.task_id, payload),
                        on_item_result=(lambda payload: emit("item_result", task.task_id, payload))
                        if task.stream_item_results else None,
                    )
            except Exception as error:
                # Last boundary around the executor, not a silent retry.
                logger.exception("Unhandled analysis task failure: %s", task.task_id)
                result = failed_task(task, runtime_error(
                    "execution", type(error).__name__, error,
                ))
            emit("task_result", task.task_id, result)
            # A resident idle worker must not retain the last audio result.
            del result, task, command
    except EOFError:
        # The owning parent closed the command channel.
        return
    except Exception as error:
        logger.exception("Analysis worker failed for station %s", station_id)
        try:
            emit("worker_error", payload=runtime_error(
                "worker", type(error).__name__, error,
            ))
        except (OSError, EOFError):
            logger.exception("Cannot send worker failure to parent")
    finally:
        if save_executor is not None:
            save_executor.shutdown(wait=True)
        if models is not None:
            models.close()
        connection.close()
