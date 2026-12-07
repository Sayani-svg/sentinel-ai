"""add role change audit metadata

Revision ID: a1f4c9d2e7b3
Revises: 3b8caabe1c5f
Create Date: 2026-12-03 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1f4c9d2e7b3'
down_revision: Union[str, None] = '3b8caabe1c5f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('audit_logs') as batch_op:
        batch_op.add_column(sa.Column('target_user_id', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('previous_role', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('new_role', sa.String(), nullable=True))
        batch_op.create_foreign_key(
            'fk_audit_logs_target_user_id_users',
            'users',
            ['target_user_id'],
            ['id'],
        )


def downgrade() -> None:
    with op.batch_alter_table('audit_logs') as batch_op:
        batch_op.drop_constraint(
            'fk_audit_logs_target_user_id_users', type_='foreignkey'
        )
        batch_op.drop_column('new_role')
        batch_op.drop_column('previous_role')
        batch_op.drop_column('target_user_id')
