from stovewatch.camera import CameraConfig, load_camera_config


def test_env_file_is_read_literally(tmp_path):
    env = tmp_path / ".reolink"
    env.write_text('USERNAME_CAM=admin\nPASSWORD_CAM="pa$$w:rd@x"\nIP_ADDR="192.168.178.239"\n')
    cfg = load_camera_config(env)
    assert cfg.user == "admin"
    assert cfg.password == "pa$$w:rd@x"
    assert cfg.host == "192.168.178.239"


def test_rtsp_url_escapes_password():
    url = CameraConfig(host="10.0.0.2", user="admin", password="a$b:c@d/e").rtsp_url()
    assert url == "rtsp://admin:a%24b%3Ac%40d%2Fe@10.0.0.2:554/h264Preview_01_main"


def test_other_cameras_set_port_and_stream_paths(tmp_path, monkeypatch):
    """Any RTSP camera: port and stream paths come from the settings; the defaults are the Reolink ones."""
    from stovewatch.camera import audio_cmd, load_camera_config

    for k in ("RTSP_PORT", "RTSP_PATH", "RTSP_AUDIO_PATH", "USERNAME_CAM", "PASSWORD_CAM", "IP_ADDR"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("USERNAME_CAM=u\nPASSWORD_CAM=p\nIP_ADDR=192.0.2.5\n")
    cfg = load_camera_config(env)
    assert cfg.rtsp_url() == "rtsp://u:p@192.0.2.5:554/h264Preview_01_main"
    env.write_text(
        "USERNAME_CAM=u\nPASSWORD_CAM=p\nIP_ADDR=192.0.2.5\nRTSP_PORT=8554\nRTSP_PATH=/stream1\nRTSP_AUDIO_PATH=stream1\n"
    )
    cfg = load_camera_config(env)
    assert cfg.rtsp_url() == "rtsp://u:p@192.0.2.5:8554/stream1"
    cmd = audio_cmd(cfg)
    assert cmd[cmd.index("-i") + 1] == "rtsp://u:p@192.0.2.5:8554/stream1"
