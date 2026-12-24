from datetime import datetime, timezone

import pytest

from client.auth.backend_client import BackendAuthError
from client.auth.stub import offline_service


def test_offline_lifecycle(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline client used a real service")

    monkeypatch.setattr("client.auth.backend_client.urlopen", forbidden)
    monkeypatch.setattr("client.auth.service.SessionStore", forbidden)
    monkeypatch.setattr("client.auth.service.get_hwid", forbidden)
    service = offline_service()
    email = "demo@example.test"
    with pytest.raises(BackendAuthError) as failure:
        service.login(email, "reject")
    assert failure.value.status_code == 401
    session = service.register_and_login(email, "demo", "key")
    assert service.restore_session() == session
    service.logout()
    assert service.restore_session() is None
    assert service.validate_session(session) is None
    trial = service.start_trial(email, "demo")
    assert trial.license_type == "trial"
    service.client.transport.expires = datetime.now(timezone.utc)
    assert service.validate_session(trial) is None
    assert service.restore_session() is None
