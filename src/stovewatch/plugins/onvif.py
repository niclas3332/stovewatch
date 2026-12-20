"""Plugin onvif: IR mode of the camera over ONVIF, read once a minute and kept with IR_MODE (see camera.IrKeeper)."""

from __future__ import annotations

from stovewatch.camera import IrKeeper, Onvif, OnvifConfig
from stovewatch.plugins import Plugin


class OnvifPlugin(Plugin):
    name = "onvif"

    def __init__(self, cfg: OnvifConfig, keeper: IrKeeper | None = None):
        super().__init__()
        self.cfg = cfg
        self.keeper = keeper or IrKeeper(Onvif(cfg))

    def values(self) -> dict:
        return {"ir_mode": self.keeper.check()}

    def info(self) -> dict:
        error = self.error or self.keeper.error
        return {"name": self.name, "enabled": True, "ok": error is None, "text": error or self.text()}

    def text(self) -> str:
        mode = self.keeper.mode or "not read yet"
        keep = f", kept at {self.cfg.ir_mode}" if self.cfg.ir_mode else ""
        return f"IR mode {mode}{keep}"
