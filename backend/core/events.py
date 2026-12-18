from enum import StrEnum


class EventType(StrEnum):
    """What `events.event_type` may hold.

    Kept in Python rather than a Postgres ENUM so Phase 6 can add a type without
    a migration. `events.event_type` is a plain String column; this enum is what
    validates it (same approach as Tone).
    """

    SIGNED_IN = "signed_in"
    SEARCHED = "searched"
    FAVORITE_ADDED = "favorite_added"
    FAVORITE_REMOVED = "favorite_removed"
