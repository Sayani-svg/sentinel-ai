"""Create the first Admin account interactively.

Run this from the backend directory with the same environment (``.env`` or
exported variables) the API uses:

    python -m app.cli.bootstrap_admin

The command refuses to run when an Admin already exists. It prompts for the new
account's name and email and reads the password with :func:`getpass.getpass`, so
the password is never taken from a command-line argument, shell history or an
environment variable. A typed confirmation phrase is required before the write.

No credentials are hardcoded or printed. The password is hashed with the same
bcrypt routine as public registration, and the bootstrap is recorded in the audit
trail in the same transaction as the account.
"""

from __future__ import annotations

import argparse
import getpass
from collections.abc import Sequence

from pydantic import ValidationError

from app.core.config import get_settings
from app.database.session import SessionLocal
from app.schemas.auth import UserRegisterRequest
from app.services.admin_service import (
    AdminAlreadyExistsError,
    AdminServiceError,
    AuditRequiredError,
    BootstrapEmailConflictError,
    admin_account_exists,
    bootstrap_admin,
)

CONFIRMATION_PHRASE: str = "CREATE FIRST ADMIN"
NAME_PROMPT: str = "Admin display name: "
EMAIL_PROMPT: str = "Admin email: "
PASSWORD_PROMPT: str = "Admin password (input hidden): "
PASSWORD_CONFIRM_PROMPT: str = "Confirm password (input hidden): "


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the non-secret parts of the bootstrap command line.

    Args:
        argv: Arguments to parse, or ``None`` to read ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed ``name`` and ``email`` values, either optional.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Create the first Sentinel AI Admin account. Refuses if an Admin "
            "already exists. The password is prompted for and never accepted "
            "as an argument."
        )
    )
    parser.add_argument("--name", help="Admin display name; prompted when omitted.")
    parser.add_argument("--email", help="Admin email; prompted when omitted.")
    return parser.parse_args(argv)


def _prompt_password() -> str:
    """Read and confirm the new password without echoing it.

    Returns:
        str: The confirmed plaintext password.

    Raises:
        ValueError: If the two entries do not match.
    """
    password = getpass.getpass(PASSWORD_PROMPT)
    confirmation = getpass.getpass(PASSWORD_CONFIRM_PROMPT)
    if password != confirmation:
        raise ValueError("The passwords do not match.")
    return password


def _print_validation_errors(error: ValidationError) -> None:
    """Report field names and messages without echoing submitted values.

    Pydantic's rendered ``str(exc)`` can include the rejected input, which may be
    a password. Only the field location and the validator's message are printed.

    Args:
        error: The validation failure to report.
    """
    print("The supplied details are invalid:")
    for detail in error.errors():
        location = ".".join(str(part) for part in detail.get("loc", ())) or "field"
        message = detail.get("msg", "invalid value")
        print(f"  - {location}: {message}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the interactive first-Admin bootstrap.

    Args:
        argv: Command-line arguments, or ``None`` to read ``sys.argv``.

    Returns:
        int: ``0`` when the Admin was created, ``1`` for every refusal or abort.
    """
    args = _parse_args(argv)
    settings = get_settings()
    db = SessionLocal()

    try:
        if admin_account_exists(db):
            print("Refusing to bootstrap: an Admin account already exists.")
            return 1
        db.rollback()

        try:
            name = args.name or input(NAME_PROMPT).strip()
            email = args.email or input(EMAIL_PROMPT).strip()
            password = _prompt_password()
            payload = UserRegisterRequest(name=name, email=email, password=password)
        except (EOFError, KeyboardInterrupt):
            print("\nAborted. No account was created.")
            return 1
        except ValidationError as exc:
            _print_validation_errors(exc)
            print("No account was created.")
            return 1
        except ValueError as exc:
            print(str(exc))
            print("No account was created.")
            return 1

        print("About to create the first Admin account:")
        print(f"  Name:  {payload.name}")
        print(f"  Email: {payload.email}")
        print("  Role:  Admin")
        try:
            confirmation = input(
                f"Type '{CONFIRMATION_PHRASE}' to proceed: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted. No account was created.")
            return 1

        if confirmation != CONFIRMATION_PHRASE:
            print("Confirmation did not match. No account was created.")
            return 1

        try:
            account = bootstrap_admin(
                db,
                name=payload.name,
                email=str(payload.email),
                password=password,
                settings=settings,
            )
        except AdminAlreadyExistsError:
            print("Refusing to bootstrap: an Admin account already exists.")
            return 1
        except BootstrapEmailConflictError:
            print(
                "An account already uses that email address. "
                "No account was created."
            )
            return 1
        except AuditRequiredError:
            print(
                "Audit logging must be enabled to create an Admin. "
                "No account was created."
            )
            return 1
        except AdminServiceError:
            print(
                "The Admin account could not be created. "
                "Check the server log for details."
            )
            return 1

        print(f"Created Admin account {account.id} for {account.email}.")
        print("Log in with the password you entered. Change it if policy requires.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
