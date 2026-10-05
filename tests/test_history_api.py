import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'


def test_history_endpoint_returns_list():
    response = client.get('/history')
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_compare_and_history_work():
    img1 = np.zeros((80, 80, 3), dtype=np.uint8)
    img2 = np.full((80, 80, 3), 255, dtype=np.uint8)
    _, b1 = cv2.imencode('.png', img1)
    _, b2 = cv2.imencode('.png', img2)

    response = client.post(
        '/compare',
        files={
            'image1': ('a.png', b1.tobytes(), 'image/png'),
            'image2': ('b.png', b2.tobytes(), 'image/png'),
        },
        params={'method': 'agent'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert 'verdict' in payload
    assert 'final_score' in payload

    history = client.get('/history')
    assert history.status_code == 200
    assert isinstance(history.json(), list)
    assert any(item.get('methodRequested') == 'agent' for item in history.json())
