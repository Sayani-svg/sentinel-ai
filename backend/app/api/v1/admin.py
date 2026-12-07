"""Admin-only account administration routes.

Changing a role is an authority transfer, so the route is guarded by
:data:`~app.core.dependencies.require_admin` and the service repeats the Admin
check before it mutates anything. The role change and its audit entry are written
in one transaction by :func:`~app.services.admin_service.change_user_role`.

The route returns the updated :class:`~app.schemas.user.UserRead`, which omits
``password_hash`` by construction. It never accepts or returns credentials, and
the audit entry records roles and account ids rather than secrets.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.dependencies import get_db, require_admin
from app.core.logger import get_logger
from app.middleware.rate_limit import resolve_client_key
from app.models.user import User
from app.schemas.admin import UserRoleUpdateRequest
from app.schemas.user import UserRead
from app.services.admin_service import (
    AdminServiceError,
    AuditRequiredError,
    AuditWriteError,
    InvalidRoleError,
    LastAdminError,
    UnknownUserError,
    change_user_role,
)

logger = get_logger(__name__)

router = APIRouter()

_ERROR_RESPONSES: dict[int | str, dict[str, str]] = {
    status.HTTP_401_UNAUTHORIZED: {
        "description": "The bearer token is missing, invalid or expired."
    },
    status.HTTP_403_FORBIDDEN: {
        "description": "The account is not an Admin."
    },
    status.HTTP_404_NOT_FOUND: {
        "description": "No account has the requested id."
    },
    status.HTTP_409_CONFLICT: {
        "description": "The change would leave the database with no Admin."
    },
    status.HTTP_422_UNPROCESSABLE_ENTITY: {
        "description": "The requested role is not Viewer, Analyst or Admin."
    },
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "description": "Audit logging is unavailable, so the change was not made."
    },
}


@router.patch(
    "/users/{user_id}/role",
    response_model=UserRead,
    summary="Change an account's role",
    responses=_ERROR_RESPONSES,
)
def update_user_role(
    request: Request,
    payload: UserRoleUpdateRequest,
    user_id: int = Path(..., ge=1, description="Identifier of the account to update."),
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Assign a recognised role to an existing account.

    Args:
        request: Incoming request, used to resolve the client address for the
            audit trail.
        payload: The role to assign.
        user_id: Identifier of the account whose role should change.
        current_user: Authenticated Admin performing the change.
        db: Database session.
        settings: Application settings, including whether auditing is enabled.

    Returns:
        User: The updated account, without its password hash.

    Raises:
        HTTPException: 404 when no account has that id, 409 when the change would
            demote the last Admin, 422 when the role is not recognised, 503 when
            the change cannot be audited, and 500 when it cannot be stored.
    """
    try:
        return change_user_role(
            db,
            target_user_id=user_id,
            new_role=payload.role.value,
            actor=current_user,
            ip_address=resolve_client_key(request),
            settings=settings,
        )
    except UnknownUserError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No account exists with id {exc.user_id}.",
        ) from exc
    except LastAdminError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Account {exc.user_id} is the last Admin and cannot be demoted."
            ),
        ) from exc
    except InvalidRoleError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{exc.role!r} is not a recognised role.",
        ) from exc
    except AuditRequiredError as exc:
        logger.error(
            "Role change for account %d was refused because auditing is disabled.",
            user_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Role changes require audit logging, which is disabled.",
        ) from exc
    except AuditWriteError as exc:
        logger.error(
            "Role change for account %d could not be audited.", user_id
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The role change could not be audited.",
        ) from exc
    except AdminServiceError as exc:
        logger.error(
            "Role change for account %d failed: %s", user_id, exc.__class__.__name__
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The role change could not be stored.",
        ) from exc
