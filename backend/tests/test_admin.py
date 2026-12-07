"""Tests for first-Admin bootstrap and Admin-only role management.

Every test runs against the private in-memory SQLite database from ``conftest.py``.
The API tests go through the real router and dependency chain, so a Viewer or
Analyst failure is proven at the same boundary a direct HTTP caller would hit.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.models.audit_log import AuditLog
from app.models.user import User
from app.schemas.audit import AuditAction
from app.schemas.user import UserRole
from app.services.admin_service import (
    AdminAlreadyExistsError,
    AuditRequiredError,
    AuditWriteError,
    BootstrapEmailConflictError,
    bootstrap_admin,
)

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

ADMIN_ROLE_URL = "/api/v1/admin/users/{user_id}/role"

VALID_PASSWORD = "correct-horse-battery-staple"

CLIENT_IP = "203.0.113.9"


def seed_user(
    engine: Engine,
    *,
    role: str,
    email: str,
    name: str = "Probe User",
) -> int:
    """Insert an account with the given role and return its id.

    Args:
        engine: Test database engine.
        role: Role stored on the row.
        email: Email address for the new account.
        name: Display name for the new account.

    Returns:
        int: The generated primary key.
    """
    with Session(bind=engine) as db:
        user = User(
            name=name,
            email=email,
            password_hash=hash_password(VALID_PASSWORD),
            role=role,
            created_at=datetime.now(timezone.utc),
        )
        db.add(user)
        db.commit()
        return int(user.id)


def bearer(user_id: int, ip_address: str = CLIENT_IP) -> dict[str, str]:
    """Build request headers for an authenticated account.

    Args:
        user_id: Account id to embed as the token subject.
        ip_address: Address the request appears to come from.

    Returns:
        dict[str, str]: Authorization and forwarded-for headers.
    """
    return {
        "Authorization": f"Bearer {create_access_token(subject=str(user_id))}",
        "X-Forwarded-For": ip_address,
    }


def change_role(
    client: TestClient,
    *,
    target_user_id: int,
    role: str,
    actor_id: int | None = None,
) -> object:
    """Send one role change request.

    Args:
        client: Client bound to the test database.
        target_user_id: Account whose role is being changed.
        role: New role value to send.
        actor_id: Account performing the request, or ``None`` to omit credentials.

    Returns:
        object: The HTTP response.
    """
    headers = bearer(actor_id) if actor_id is not None else None
    return client.patch(
        ADMIN_ROLE_URL.format(user_id=target_user_id),
        json={"role": role},
        headers=headers,
    )


def load_role(engine: Engine, user_id: int) -> str:
    """Read one account's stored role.

    Args:
        engine: Test database engine.
        user_id: Account id to read.

    Returns:
        str: The stored role value.
    """
    with Session(bind=engine) as db:
        user = db.get(User, user_id)
        assert user is not None
        return user.role


def load_audit_entries(engine: Engine) -> list[AuditLog]:
    """Read every audit entry in insertion order.

    Args:
        engine: Test database engine.

    Returns:
        list[AuditLog]: Detached audit records.
    """
    with Session(bind=engine) as db:
        return list(db.scalars(select(AuditLog).order_by(AuditLog.id)))


class TestRoleManagementAuthorization:
    """The Admin-only gate on ``PATCH /api/v1/admin/users/{id}/role``."""

    def test_anonymous_requests_are_rejected(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """No credential means no role management."""
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        response = change_role(
            db_client, target_user_id=target_id, role=UserRole.ANALYST.value
        )

        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []

    def test_a_viewer_cannot_manage_roles(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """A Viewer cannot promote itself or anyone else."""
        actor_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="target@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 403
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []

    def test_an_analyst_cannot_manage_roles(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """Analyst authority does not extend to account administration."""
        actor_id = seed_user(
            engine, role=UserRole.ANALYST.value, email="analyst@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="target@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 403
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []


class TestRoleManagement:
    """Successful and refused role changes made by an Admin."""

    def test_an_admin_can_promote_a_viewer_to_analyst(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """The promotion is persisted and returned without secret material."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 200
        body = response.json()
        assert body["id"] == target_id
        assert body["role"] == UserRole.ANALYST.value
        assert set(body) == {"id", "name", "email", "role", "created_at"}
        assert load_role(engine, target_id) == UserRole.ANALYST.value

    def test_an_admin_can_demote_an_analyst_to_viewer(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """A recognised lower role is accepted while another Admin remains."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.ANALYST.value, email="analyst@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.VIEWER.value,
            actor_id=actor_id,
        )

        assert response.status_code == 200
        assert response.json()["role"] == UserRole.VIEWER.value
        assert load_role(engine, target_id) == UserRole.VIEWER.value

    @pytest.mark.parametrize(
        "payload",
        [
            {"role": "Superuser"},
            {"role": "admin"},
            {"role": ""},
            {},
            {"role": "Analyst", "extra": "value"},
        ],
    )
    def test_invalid_role_payloads_are_rejected(
        self,
        db_client: TestClient,
        engine: Engine,
        payload: dict[str, object],
    ) -> None:
        """Only a bare, exactly-cased recognised role is accepted."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        response = db_client.patch(
            ADMIN_ROLE_URL.format(user_id=target_id),
            json=payload,
            headers=bearer(actor_id),
        )

        assert response.status_code == 422
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []

    def test_a_missing_target_user_is_reported_as_not_found(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """An id that matches no account is a 404, not a silent success."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=999_999,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 404
        assert load_audit_entries(engine) == []

    def test_the_last_admin_cannot_be_demoted(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """The system cannot be left with no Admin account."""
        admin_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=admin_id,
            role=UserRole.VIEWER.value,
            actor_id=admin_id,
        )

        assert response.status_code == 409
        assert load_role(engine, admin_id) == UserRole.ADMIN.value
        assert load_audit_entries(engine) == []

    def test_an_admin_may_demote_another_admin_when_one_remains(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """The last-Admin guard is a floor, not a ban on all Admin demotions."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="other@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 200
        assert load_role(engine, target_id) == UserRole.ANALYST.value
        assert load_role(engine, actor_id) == UserRole.ADMIN.value


class TestRoleChangeAudit:
    """The audit trail written for a role change."""

    def test_a_role_change_records_actor_target_roles_time_and_address(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """The entry names both parties and both role values."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )
        assert response.status_code == 200

        entries = load_audit_entries(engine)
        assert len(entries) == 1
        entry = entries[0]
        assert entry.user_id == actor_id
        assert entry.target_user_id == target_id
        assert entry.action_performed == AuditAction.USER_ROLE_CHANGED.value
        assert entry.previous_role == UserRole.VIEWER.value
        assert entry.new_role == UserRole.ANALYST.value
        assert entry.ip_address == CLIENT_IP
        assert isinstance(entry.timestamp, datetime)

    def test_a_no_op_change_writes_no_audit_entry(
        self, db_client: TestClient, engine: Engine
    ) -> None:
        """Asking for the role an account already holds is not a change."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.ANALYST.value, email="analyst@example.com"
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 200
        assert load_audit_entries(engine) == []


class TestAdministrativeAuditAvailability:
    """Administrative changes refuse to commit without their audit entry."""

    def test_role_changes_are_refused_when_auditing_is_disabled(
        self,
        db_client: TestClient,
        engine: Engine,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The route reports unavailable rather than changing authority silently."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )
        monkeypatch.setattr(settings, "ENABLE_AUDIT_LOGGING", False)

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 503
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []

    def test_an_audit_write_failure_rolls_back_the_role_change(
        self,
        db_client: TestClient,
        engine: Engine,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed audit entry cannot leave a committed role update behind."""
        actor_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )
        target_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        def fail_audit(*args: object, **kwargs: object) -> None:
            raise SQLAlchemyError("audit store unavailable")

        monkeypatch.setattr(
            "app.services.admin_service.record_audit_action", fail_audit
        )

        response = change_role(
            db_client,
            target_user_id=target_id,
            role=UserRole.ANALYST.value,
            actor_id=actor_id,
        )

        assert response.status_code == 503
        assert load_role(engine, target_id) == UserRole.VIEWER.value
        assert load_audit_entries(engine) == []

    def test_bootstrap_is_refused_when_auditing_is_disabled(
        self, engine: Engine, settings: Settings
    ) -> None:
        """The first Admin cannot be created without an audit trail."""
        disabled = settings.model_copy(update={"ENABLE_AUDIT_LOGGING": False})

        with Session(bind=engine) as db:
            with pytest.raises(AuditRequiredError):
                bootstrap_admin(
                    db,
                    name="Root Operator",
                    email="root@example.com",
                    password=VALID_PASSWORD,
                    settings=disabled,
                )

        with Session(bind=engine) as db:
            assert list(db.scalars(select(User))) == []
        assert load_audit_entries(engine) == []

    def test_a_bootstrap_audit_failure_creates_no_admin(
        self, engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The account and its bootstrap audit entry are one unit."""
        def fail_audit(*args: object, **kwargs: object) -> None:
            raise SQLAlchemyError("audit store unavailable")

        monkeypatch.setattr(
            "app.services.admin_service.record_audit_action", fail_audit
        )

        with Session(bind=engine) as db:
            with pytest.raises(AuditWriteError):
                bootstrap_admin(
                    db,
                    name="Root Operator",
                    email="root@example.com",
                    password=VALID_PASSWORD,
                    settings=settings,
                )

        with Session(bind=engine) as db:
            assert list(db.scalars(select(User))) == []
        assert load_audit_entries(engine) == []


class TestBootstrap:
    """The first-Admin service used by the local bootstrap command."""

    def test_bootstrap_creates_the_first_admin(
        self, engine: Engine, settings: Settings
    ) -> None:
        """With no Admin present, bootstrap writes a hashed Admin and an audit row."""
        with Session(bind=engine) as db:
            account = bootstrap_admin(
                db,
                name="Root Operator",
                email="root@example.com",
                password=VALID_PASSWORD,
                settings=settings,
            )
            account_id = int(account.id)

        with Session(bind=engine) as db:
            stored = db.get(User, account_id)
            assert stored is not None
            assert stored.role == UserRole.ADMIN.value
            assert stored.password_hash != VALID_PASSWORD
            assert stored.password_hash.startswith("$2b$")

        entries = load_audit_entries(engine)
        assert len(entries) == 1
        assert entries[0].action_performed == AuditAction.ADMIN_BOOTSTRAPPED.value
        assert entries[0].user_id == account_id
        assert entries[0].target_user_id == account_id
        assert entries[0].previous_role is None
        assert entries[0].new_role == UserRole.ADMIN.value

    def test_bootstrap_refuses_when_an_admin_already_exists(
        self, engine: Engine, settings: Settings
    ) -> None:
        """A second bootstrap cannot mint another Admin."""
        existing_id = seed_user(
            engine, role=UserRole.ADMIN.value, email="root@example.com"
        )

        with Session(bind=engine) as db:
            with pytest.raises(AdminAlreadyExistsError):
                bootstrap_admin(
                    db,
                    name="Another Root",
                    email="other-root@example.com",
                    password=VALID_PASSWORD,
                    settings=settings,
                )

        with Session(bind=engine) as db:
            admins = list(
                db.scalars(
                    select(User).where(User.role == UserRole.ADMIN.value)
                )
            )
        assert [int(admin.id) for admin in admins] == [existing_id]
        assert load_audit_entries(engine) == []

    def test_bootstrap_refuses_an_email_that_is_already_registered(
        self, engine: Engine, settings: Settings
    ) -> None:
        """The unique email contract holds even when no Admin exists yet."""
        existing_id = seed_user(
            engine, role=UserRole.VIEWER.value, email="viewer@example.com"
        )

        with Session(bind=engine) as db:
            with pytest.raises(BootstrapEmailConflictError):
                bootstrap_admin(
                    db,
                    name="Root Operator",
                    email="viewer@example.com",
                    password=VALID_PASSWORD,
                    settings=settings,
                )

        with Session(bind=engine) as db:
            users = list(db.scalars(select(User)))
        assert [int(user.id) for user in users] == [existing_id]
        assert load_audit_entries(engine) == []
