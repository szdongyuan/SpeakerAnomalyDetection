"""Use the launcher's Windows runtime ordering before collecting PyQt tests."""

from base.qt_runtime import preload_system_msvcp

preload_system_msvcp()
