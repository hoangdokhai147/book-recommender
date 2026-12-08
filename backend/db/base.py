from sqlalchemy.orm import declarative_base

Base = declarative_base()

# Do not import models here (circular import with backend.models).
# migration/env.py imports backend.models so Alembic sees every table.
