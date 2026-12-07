"""Pydantic schemas for administrative account management.

``extra="forbid"`` mirrors the authentication schemas: a role change request may
carry only the role, so a caller cannot smuggle in an account id or any other
field that the route would otherwise ignore.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.schemas.user import UserRole


class UserRoleUpdateRequest(BaseModel):
    """Payload for changing one account's role."""

    model_config = ConfigDict(extra="forbid")

    role: UserRole
