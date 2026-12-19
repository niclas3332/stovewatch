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
