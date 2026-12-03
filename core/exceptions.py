"""All custom exceptions of the dispatch system.

Every error has ``DispatchError`` as its parent, so callers can catch one class
for any expected business problem, while real bugs (``TypeError`` and so on)
are never hidden.
"""


class DispatchError(Exception):
    """Parent of every expected error in the dispatch system."""


class NoUnitAvailableError(DispatchError):
    """No idle unit can handle the incident right now."""


class IncidentNotFoundError(DispatchError):
    """No waiting incident has the requested id."""


class InvalidIncidentError(DispatchError):
    """The incident has a missing, wrong or out-of-range value."""


class UnitAlreadyAssignedError(DispatchError):
    """The unit is already working on another incident."""


class RouteNotFoundError(DispatchError):
    """There is no open road path between the two points."""


class InvalidStateTransitionError(DispatchError):
    """The unit cannot move from its current status to the requested one."""


class AuthorizationError(DispatchError):
    """The user is not allowed to perform this action."""
