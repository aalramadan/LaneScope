import types

from lanescope.cuda import nvrtc


def test_nvrtc_loads_the_builtins_of_its_version_from_its_own_folder(tmp_path, monkeypatch):
    library = tmp_path / "libnvrtc.so.13"
    builtins = tmp_path / "libnvrtc-builtins.so.13.5"
    for path in (library, builtins, tmp_path / "libnvrtc-builtins.so.12.9"):
        path.write_text("")
    loaded = []

    def version(major, minor):
        major._obj.value, minor._obj.value = 13, 5
        return 0

    def load(path):
        loaded.append(path)
        return types.SimpleNamespace(
            nvrtcGetErrorString=types.SimpleNamespace(), nvrtcVersion=version
        )

    monkeypatch.setattr(nvrtc.ctypes, "CDLL", load)
    nvrtc._load(library)
    assert loaded == [str(library), str(builtins)]
