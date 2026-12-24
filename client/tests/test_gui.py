"""Optional real Tk smoke test for interactive machines."""
import os
from unittest.mock import Mock

import pytest


@pytest.mark.skipif(not os.getenv("CLIENT_TK_TEST"), reason="requires a desktop")
def test_desktop():
    import numpy as np
    from client.auth.stub import offline_service
    from client.planner.round_planner_gui import PlannerGUI
    from client.vision.piece_bank_detector import PieceBankDetector, PieceBankDetectorConfig

    auth = offline_service()
    app = PlannerGUI("auto", auth, auth.login("demo@example.test", "demo"))
    try:
        app.update()
        square = np.pad(np.ones((2, 2)), ((0, 3), (0, 3)))
        for panel in app.panels:
            panel.editor.set_data(square)
        app._start_timer()
        app._submit()
        assert app.controller.state.score > 0
        assert (app.move_panels[0].preview.get_data() == 2).sum() == 4
        app._undo_last_cycle()
        assert app.controller.state.score == 0
        frame = np.zeros((120, 360, 3), dtype=np.uint8)
        for x in (40, 160, 280):
            frame[40:80, x:x+40] = (0, 0, 255)
        detector = PieceBankDetector(PieceBankDetectorConfig(bank_roi_norm_xyxy=(0, 0, 1, 1)))
        app.live_parser = Mock()
        app.live_parser.process_once.return_value = detector.detect_piece_bank(frame)
        app.agent.best_plan = Mock(wraps=app.agent.best_plan)
        app._on_live_trigger()
        app.agent.best_plan.assert_called_once()
        assert app.controller.state.score > 0
        assert app.panels[2].editor.get_data().sum() == 4
    finally:
        app._on_close()
