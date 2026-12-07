"""Administrative account management.

Two operations live here: creating the first Admin from a local command, and
changing an existing account's role from an Admin-only route. Both write their
audit entry on the same session as the account change, so authority cannot move
without a record of who moved it.

The service layer is transport agnostic. It raises the typed errors below and
never :class:`fastapi.HTTPException`, leaving status-code mapping to the router
exactly as :mod:`app.services.auth_service` does for registration.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logger import get_logger
from app.core.security import hash_password
from app.models.user import User
from app.schemas.audit import AuditAction
from app.schemas.user import VALID_ROLE_VALUES, UserRole
from app.services.report_service import record_audit_action

logger = get_logger(__name__)

#: Address recorded for a role change made by the local bootstrap command rather
#: than an HTTP request. It is not a client address and must not be mistaken for
#: one, so it is namespaced rather than left blank.
BOOTSTRAP_IP_ADDRESS: Final[str] = "local-bootstrap-cli"

#: Advisory lock key that serialises first-Admin bootstrap attempts on
#: PostgreSQL. The value spells ``SENTINEL`` in ASCII and fits a signed 64-bit
#: integer, which is what ``pg_advisory_xact_lock`` accepts.
_BOOTSTRAP_ADVISORY_LOCK_KEY: Final[int] = 0x53454E54494E454C


class AdminServiceError(Exception):
    """Base class for administrative account failures."""


class InvalidRoleError(AdminServiceError):
    """Raised when a role outside the recognised set is requested."""

    def __init__(self, role: object) -> None:
        """Record the rejected value for logging.

        Args:
            role: The role value that was requested.
        """
        super().__init__(role)
        self.role = role


class UnknownUserError(AdminServiceError):
    """Raised when no account matches the requested id."""

    def __init__(self, user_id: int) -> None:
        """Record the id that matched nothing, for logging.

        Args:
            user_id: The account id that was requested.
        """
        super().__init__(user_id)
        self.user_id = user_id


class AdminAlreadyExistsError(AdminServiceError):
    """Raised when bootstrap runs against a database that already has an Admin."""


class BootstrapEmailConflictError(AdminServiceError):
    """Raised when the bootstrap email already belongs to an account."""

    def __init__(self, email: str) -> None:
        """Record the conflicting address, which is not secret.

        Args:
            email: The address that is already registered.
        """
        super().__init__(email)
        self.email = email


class LastAdminError(AdminServiceError):
    """Raised when a change would leave the database with no Admin account."""

    def __init__(self, user_id: int) -> None:
        """Record the Admin whose demotion was refused.

        Args:
            user_id: The account that would have lost the Admin role.
        """
        super().__init__(user_id)
        self.user_id = user_id


class AuditRequiredError(AdminServiceError):
    """Raised when an administrative change is attempted without auditing."""


class AuditWriteError(AdminServiceError):
    """Raised when the audit entry for an administrative change cannot be staged."""


def _acquire_bootstrap_lock(db: Session) -> None:
    """Serialise bootstrap attempts where the database supports advisory locks.

    PostgreSQL is the only supported production database, and it is the only
    backend here that can make the check-then-create sequence safe across
    processes. SQLite is used by the test suite as a local stand-in and has no
    equivalent, so the lock is a deliberate no-op there.

    Args:
        db: Active database session.
    """
    bind = db.get_bind()
    if bind.dialect.name != "postgresql":
        return
    db.execute(select(func.pg_advisory_xact_lock(_BOOTSTRAP_ADVISORY_LOCK_KEY)))


def _require_audit_logging(settings: Settings) -> None:
    """Refuse an administrative change when its audit trail is unavailable.

    Args:
        settings: Application settings, including whether auditing is enabled.

    Raises:
        AuditRequiredError: If auditing is disabled.
    """
    if not settings.ENABLE_AUDIT_LOGGING:
        raise AuditRequiredError(
            "Audit logging must be enabled for administrative changes."
        )


def _stage_admin_audit(
    db: Session,
    *,
    user_id: int,
    action: AuditAction,
    ip_address: str,
    settings: Settings,
    target_user_id: int,
    previous_role: str | None,
    new_role: str | None,
) -> None:
    """Stage the audit entry that must commit with an administrative change.

    Args:
        db: Active database session.
        user_id: Account that performed the action.
        action: Audit action to record.
        ip_address: Client address the action came from.
        settings: Application settings, including whether auditing is enabled.
        target_user_id: Account affected by the action.
        previous_role: Role held by the target before the change, when known.
        new_role: Role granted to the target by the change, when known.

    Raises:
        AuditRequiredError: If auditing is disabled.
        AuditWriteError: If the entry cannot be staged.
    """
    _require_audit_logging(settings)
    try:
        entry = record_audit_action(
            db,
            user_id=user_id,
            action=action,
            ip_address=ip_address,
            settings=settings,
            commit=False,
            target_user_id=target_user_id,
            previous_role=previous_role,
            new_role=new_role,
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Could not stage audit action %s for account %d.", action.value, user_id
        )
        raise AuditWriteError(
            "The administrative action could not be audited."
        ) from exc

    if entry is None:
        db.rollback()
        raise AuditRequiredError(
            "Audit logging must be enabled for administrative changes."
        )


def count_admins(db: Session) -> int:
    """Return how many accounts currently hold the Admin role.

    Args:
        db: Active database session.

    Returns:
        int: Number of Admin accounts.
    """
    statement = select(func.count(User.id)).where(User.role == UserRole.ADMIN.value)
    return int(db.scalar(statement) or 0)


def admin_account_exists(db: Session) -> bool:
    """Return whether the database already contains an Admin account.

    Args:
        db: Active database session.

    Returns:
        bool: True when at least one Admin exists.
    """
    return count_admins(db) > 0


def change_user_role(
    db: Session,
    *,
    target_user_id: int,
    new_role: str,
    actor: User,
    ip_address: str,
    settings: Settings,
) -> User:
    """Change one account's role and record the change atomically.

    The target row and every Admin row are locked by one ordered query before
    either the role comparison or the last-Admin count is taken. Locking in
    ascending id order stops two concurrent demotions from deadlocking on each
    other, while the shared query stops them from both believing they are
    removing a different final Admin.

    Args:
        db: Active database session.
        target_user_id: Account whose role should change.
        new_role: Role to assign, as a recognised stored value.
        actor: Authenticated Admin performing the change.
        ip_address: Client address the request came from, for the audit trail.
        settings: Application settings, including whether auditing is enabled.

    Returns:
        User: The updated account, refreshed after the commit.

    Raises:
        InvalidRoleError: If ``new_role`` is not a recognised role.
        UnknownUserError: If no account matches ``target_user_id``.
        LastAdminError: If the change would demote the final Admin.
        AuditRequiredError: If auditing is disabled.
        AuditWriteError: If the audit entry cannot be staged.
        AdminServiceError: If the caller is not an Admin, or the transaction
            cannot be stored.
    """
    if new_role not in VALID_ROLE_VALUES:
        raise InvalidRoleError(new_role)

    if actor.role != UserRole.ADMIN.value:
        # The route guard already enforces this. The service repeats the check so
        # a direct caller cannot reach the mutation without an Admin actor.
        raise AdminServiceError("Only an Admin may change account roles.")

    _require_audit_logging(settings)

    locking_statement = (
        select(User)
        .where(or_(User.id == target_user_id, User.role == UserRole.ADMIN.value))
        .order_by(User.id)
        .with_for_update()
    )
    locked_users = list(db.scalars(locking_statement))
    target = next(
        (user for user in locked_users if user.id == target_user_id), None
    )
    if target is None:
        db.rollback()
        raise UnknownUserError(target_user_id)

    previous_role = target.role
    if previous_role == new_role:
        return target

    if previous_role == UserRole.ADMIN.value:
        admin_ids = [
            user.id for user in locked_users if user.role == UserRole.ADMIN.value
        ]
        if len(admin_ids) <= 1:
            db.rollback()
            logger.warning(
                "Refused to demote account %d: it is the last Admin.",
                target_user_id,
            )
            raise LastAdminError(target_user_id)

    target.role = new_role
    _stage_admin_audit(
        db,
        user_id=actor.id,
        action=AuditAction.USER_ROLE_CHANGED,
        ip_address=ip_address,
        settings=settings,
        target_user_id=target.id,
        previous_role=previous_role,
        new_role=new_role,
    )

    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Could not store the role change for account %d.", target_user_id
        )
        raise AdminServiceError("The role change could not be stored.") from exc

    db.refresh(target)
    logger.info(
        "Account %d changed the role of account %d from %s to %s.",
        actor.id,
        target.id,
        previous_role,
        new_role,
    )
    return target


def bootstrap_admin(
    db: Session,
    *,
    name: str,
    email: str,
    password: str,
    settings: Settings,
    ip_address: str = BOOTSTRAP_IP_ADDRESS,
) -> User:
    """Create the first Admin account and record the bootstrap.

    This is the only write path that can produce an Admin without an existing
    Admin. On PostgreSQL the check and the insert share one transaction guarded
    by a session-scoped advisory lock, so two processes starting at once cannot
    both observe an empty Admin set and both create one. It refuses when any
    Admin already exists, so it cannot be used as a routine privilege-escalation
    path once the system is initialised.

    Args:
        db: Active database session.
        name: Display name for the new account.
        email: Normalised email address for the new account.
        password: Plaintext password; hashed here and never stored as given.
        settings: Application settings, including whether auditing is enabled.
        ip_address: Address recorded in the audit trail for the local command.

    Returns:
        User: The persisted Admin account, without its password hash exposed.

    Raises:
        AdminAlreadyExistsError: If an Admin account already exists.
        BootstrapEmailConflictError: If the email already belongs to an account.
        AuditRequiredError: If auditing is disabled.
        AuditWriteError: If the audit entry cannot be staged.
        AdminServiceError: If the account cannot be stored.
    """
    _require_audit_logging(settings)
    _acquire_bootstrap_lock(db)

    if admin_account_exists(db):
        db.rollback()
        logger.warning("Refused to bootstrap an Admin: one already exists.")
        raise AdminAlreadyExistsError("An Admin account already exists.")

    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        db.rollback()
        raise BootstrapEmailConflictError(email)

    account = User(
        name=name,
        email=email,
        password_hash=hash_password(password),
        role=UserRole.ADMIN.value,
        created_at=datetime.now(timezone.utc),
    )
    db.add(account)

    try:
        db.flush()
        _stage_admin_audit(
            db,
            user_id=account.id,
            action=AuditAction.ADMIN_BOOTSTRAPPED,
            ip_address=ip_address,
            settings=settings,
            target_user_id=account.id,
            previous_role=None,
            new_role=UserRole.ADMIN.value,
        )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.info("Bootstrap for %s failed the unique constraint.", email)
        raise BootstrapEmailConflictError(email) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Could not store the bootstrapped Admin account.")
        raise AdminServiceError("The Admin account could not be stored.") from exc

    db.refresh(account)
    logger.info("Bootstrapped Admin account %d.", account.id)
    return account
