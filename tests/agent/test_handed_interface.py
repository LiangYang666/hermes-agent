"""A caller may hand the storage interface handle in AS the session's store.

The gateway opens a ``Persistence`` handle for a session and passes it as ``session_db``; the
interface handle is the same object. Without recognising that shape the agent treats the 1.0 handle
as a 0.23 ``SessionDB``: ``agent_interface()`` answers None, and every store write falls to names the
storage interface no longer has (``flush_token_counts``, ``create_session``,
``append_messages_batch``) — the turn then cannot persist its transcript at all.
"""

from pathlib import Path
from types import SimpleNamespace

from agent.agent_init_session import agent_interface, handed_interface, writer_interface
from persistence import ProfileScope
from persistence_assembly import Persistence


def _handle(*, read_only: bool) -> Persistence:
    """A handle that binds nothing: these tests only exercise the identity checks."""
    return Persistence(
        ProfileScope(profile_dir=Path("/tmp/handed-interface-test"), name="default"),
        read_only=read_only,
        bind=lambda: None,
        release=lambda: None,
    )


def test_writer_handle_handed_in_as_the_store_is_the_interface():
    handle = _handle(read_only=False)

    assert handed_interface(handle) is handle


def test_reader_handle_is_not_the_agent_interface():
    # A reader writes nothing: its store belongs to the file's owner, so the agent keeps the
    # caller's store as is instead of borrowing writes through a read-only handle.
    assert handed_interface(_handle(read_only=True)) is None
    assert writer_interface(None, _handle(read_only=True)) is None


def test_other_session_stores_are_left_to_the_stand_in_path():
    assert handed_interface(None) is None
    assert handed_interface(object()) is None


def test_agent_interface_finds_the_handle_a_gateway_agent_was_given():
    handle = _handle(read_only=False)
    # ``init_agent`` names the interface from what the caller handed in; the agent BORROWS it (a
    # gateway session's handle belongs to the gateway), so only ``_session_db`` holds it.
    agent = SimpleNamespace(persistence=None, _session_db=handle)
    agent.persistence = handed_interface(agent._session_db)

    assert agent_interface(agent) is handle
