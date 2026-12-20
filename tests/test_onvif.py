"""ONVIF: only with a login; the IR mode is read once a minute and, with IR_MODE, kept."""

import pytest

from stovewatch.camera import IrKeeper, OnvifConfig, OnvifError, load_onvif_config


def test_onvif_only_with_a_login(tmp_path):
    env = tmp_path / ".env"
    env.write_text("USERNAME_CAM=u\nPASSWORD_CAM=p\nIP_ADDR=192.0.2.1\n")
    assert load_onvif_config(env) is None
    env.write_text(env.read_text() + "ONVIF_USER=u\nONVIF_PASSWORD=p\n")
    cfg = load_onvif_config(env)
    assert (cfg.host, cfg.port, cfg.ir_mode) == ("192.0.2.1", 8000, None)
    env.write_text(env.read_text() + "IR_MODE=off\nONVIF_PORT=8080\n")
    cfg = load_onvif_config(env)
    assert (cfg.port, cfg.ir_mode) == (8080, "OFF")
    env.write_text(env.read_text() + "IR_MODE=on\n")
    with pytest.raises(ValueError, match="IR_MODE"):
        load_onvif_config(env)


class FakeCamera:
    def __init__(self, mode, want=None):
        self.mode, self.sets, self.fail = mode, [], False
        self.cfg = OnvifConfig("192.0.2.1", "u", "p", ir_mode=want)

    def ir_mode(self):
        if self.fail:
            raise OnvifError("onvif imaging_service: timed out")
        return self.mode

    def set_ir_mode(self, mode):
        self.sets.append(mode)
        self.mode = mode


def test_ir_mode_is_kept():
    cam = FakeCamera("AUTO", want="OFF")
    keeper = IrKeeper(cam, every_s=60)
    assert keeper.check(now=0) == "OFF" and cam.sets == ["OFF"]  # was switched to AUTO: set back
    cam.mode = "AUTO"
    assert keeper.check(now=30) == "OFF"  # not asked again within a minute
    assert keeper.check(now=61) == "OFF" and cam.sets == ["OFF", "OFF"]


def test_ir_mode_only_read_without_ir_mode_setting():
    cam = FakeCamera("AUTO")
    keeper = IrKeeper(cam)
    assert keeper.check(now=0) == "AUTO" and cam.sets == []
    cam.fail = True
    assert keeper.check(now=100) is None and "timed out" in keeper.error
