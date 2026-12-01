"""Provision, import, move, or explicitly recover a single-user deployment."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import getpass
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--import-from", type=Path)
    parser.add_argument("--business-only", action="store_true", help="Explicitly exclude legacy accounts when importing business data to a new PC")
    parser.add_argument("--create-admin", action="store_true")
    parser.add_argument("--relocate", action="store_true", help="Explicitly locate an established data root moved outside the application; does not copy files")
    parser.add_argument("--restore-backup", type=Path)
    parser.add_argument("--confirm-restore", action="store_true", help="Confirm that the application is closed and a full backup restore is intended")
    args = parser.parse_args(argv)
    if args.user_root:
        os.environ["SPEAKER_USER_ROOT"] = str(args.user_root.resolve())
    from consts.app_paths import AppPaths
    from base.deployment.bootstrap import prepare, provision_administrator, validate_root
    from base.deployment.backup import restore
    from base.deployment.legacy_import import import_legacy
    from base.deployment.state import DeploymentError, FileLock, deployment_lock, atomic_json, read_json
    paths = AppPaths.current()
    if args.data_root:
        paths = replace(paths, data_root=args.data_root.resolve())
    os.environ["SPEAKER_DATA_ROOT"] = str(paths.data_root)
    validate_root(paths)
    with ExitStack() as stack:
        stack.enter_context(deployment_lock(paths))
        if args.relocate:
            if not args.data_root or args.import_from or args.restore_backup or not paths.state_file.exists():
                raise DeploymentError("Relocation requires an existing deployment record and --data-root only")
            previous = read_json(paths.state_file)
            if Path(previous["data_root"]).exists():
                raise DeploymentError("Original data root still exists; use --import-from to copy it safely")
            if not (paths.data_root / ".deployment.json").exists():
                raise DeploymentError("Selected directory is not an established business data root")
            status = prepare(paths, activate=False, adopt=True)
            from base.deployment.bootstrap import write_state
            write_state(paths, status)
        if args.business_only and not args.import_from:
            raise DeploymentError("--business-only requires --import-from")
        if args.import_from:
            stack.enter_context(FileLock(args.import_from.resolve() / ".deployment.lock"))
            import_legacy(paths, args.import_from, args.business_only)
        if args.restore_backup:
            if not args.confirm_restore:
                raise DeploymentError("Restore requires --confirm-restore; preserve any newer business records first")
            backup = args.restore_backup.resolve()
            if not backup.is_relative_to(paths.data_root / "backups"):
                raise DeploymentError("Backup must be inside this data root's backup directory")
            atomic_json(paths.data_root / ".upgrade.json", {"version": 1, "status": "running", "backup": backup.relative_to(paths.data_root).as_posix()})
            restore(paths.data_root, backup)
            (paths.data_root / ".upgrade.json").unlink(missing_ok=True)
            status = prepare(paths, activate=False, adopt=True)
            from base.deployment.bootstrap import write_state
            write_state(paths, status)
        status = prepare(paths)
        if args.create_admin:
            username = input("Initial administrator username: ").strip()
            password = getpass.getpass("Initial administrator password: ")
            if password != getpass.getpass("Confirm password: "):
                raise DeploymentError("Passwords do not match")
            provision_administrator(paths, username, password)
            status = "ready"
        print(json.dumps({"status": status, "data_root": str(paths.data_root)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
