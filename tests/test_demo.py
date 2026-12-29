import io

import pytest
from PIL import Image

from demo import app as demo
from demo.predictor import prepare_photo


class FakePredictor:
    def predict(self, image):
        return {"size": image.size}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(demo, "predictor", FakePredictor())
    return demo.app.test_client()


def photo_file(size):
    file = io.BytesIO()
    Image.new("RGB", size, (200, 160, 140)).save(file, "PNG")
    file.seek(0)
    return file


def test_page_opens_and_has_all_models(client):
    page = client.get("/").get_data(as_text=True)
    for name, _ in demo.MODELS:
        assert name in page


def test_good_photo_is_checked(client):
    answer = client.post("/predict", data={"photo": (photo_file((300, 200)), "a.png")})
    assert answer.status_code == 200
    assert answer.json["size"] == [300, 200]


def test_bad_files_get_a_clear_message(client):
    assert client.post("/predict").status_code == 400
    answer = client.post("/predict", data={"photo": (io.BytesIO(b"not a photo"), "a.jpg")})
    assert answer.status_code == 400 and "error" in answer.json
    answer = client.post("/predict", data={"photo": (photo_file((20, 20)), "a.png")})
    assert answer.status_code == 400 and "small" in answer.json["error"]


def test_unknown_example_is_not_found(client):
    assert client.get("/example/99").status_code == 404


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "LA", "CMYK"])
def test_every_kind_of_photo_becomes_a_small_square(mode):
    small, _ = prepare_photo(Image.new("RGB", (400, 300), (200, 160, 140)).convert(mode))
    assert small.size == (256, 256) and small.mode == "RGB"


def test_black_photo_gets_a_clear_message():
    with pytest.raises(ValueError, match="black"):
        prepare_photo(Image.new("RGB", (400, 300)))
