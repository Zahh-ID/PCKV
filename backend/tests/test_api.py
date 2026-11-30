import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.main import app

client=TestClient(app)

def test_health():
    assert client.get('/api/health').status_code==200

def test_valid_code():
    data=client.post('/api/analyze',json={'code':'for i in range(5):\n    print(i)'})
    assert data.status_code==200
    assert data.json()['parse_valid'] is True

def test_syntax_error():
    data=client.post('/api/analyze',json={'code':'for i in range(5)\n    print(i)'})
    assert data.status_code==200
    assert data.json()['parse_valid'] is False


def test_contextual_syntax_errors():
    for code in ('return 3', 'break', 'continue', 'await run()'):
        response = client.post('/api/analyze', json={'code': code})
        assert response.status_code == 200
        assert response.json()['parse_valid'] is False


def test_header_results_preserved_when_later_tokenization_fails():
    response = client.post('/api/analyze', json={'code': 'def example():\n    print('})
    rules = {rule['name']: rule for rule in response.json()['rules']}
    assert rules['Titik dua pada header blok']['applicable'] is False
    assert 'Header yang terbaca' in rules['Titik dua pada header blok']['message']
    assert rules['Pasangan tanda kurung']['passed'] is False


def test_text_model_keeps_primary_reading_when_either_has_digits(monkeypatch):
    from app.services.image_processing import LineCrop

    crop = LineCrop(np.zeros((12, 50, 3), dtype=np.uint8), 0, 0, 50, 12)
    monkeypatch.delenv('CODESCRIBE_MOCK_OCR', raising=False)
    monkeypatch.setenv('CODESCRIBE_PADDLE_MODEL', 'primary')
    monkeypatch.setenv('CODESCRIBE_PADDLE_ALTERNATIVE', 'other;text')
    monkeypatch.setenv('CODESCRIBE_PADDLE_TEXT_MODEL', 'text')
    monkeypatch.setattr('app.main.decode_and_segment', lambda data: ([crop] * 3, [], 0))
    monkeypatch.setattr('app.main.indent_levels', lambda crops: [0, 0, 0])
    monkeypatch.setattr('app.main.recognize', lambda crops, levels: (
        ['print(value)', 'value = 12', 'total = item'],
        ['print(value)', 'value = 12', 'total = item']))
    monkeypatch.setattr('app.main.recognize_alternatives', lambda crops: [
        ['print(other)', 'value = 11', 'total = other'],
        ['print(result)', 'value = 17', 'total = 3'],
    ])
    response = client.post('/api/process-image', files={'image': ('page.png', b'x', 'image/png')})
    assert response.status_code == 200
    assert response.json()['code'] == 'print(result)\nvalue = 12\ntotal = item'

def test_empty_code():
    assert client.post('/api/analyze',json={'code':' '}).json()['parse_valid'] is False

def test_reject_non_image():
    assert client.post('/api/process-image',files={'image':('x.txt',b'x','text/plain')}).status_code==415

def test_reject_bad_image():
    assert client.post('/api/process-image',files={'image':('x.png',b'x','image/png')}).status_code==422


def test_projection_merges_small_gap_inside_a_text_line(monkeypatch):
    from app.services.image_processing import decode_and_segment

    monkeypatch.delenv('CODESCRIBE_TEXT_DETECTOR', raising=False)
    image = np.full((300, 500, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 25), (180, 74), (0, 0, 0), -1)
    cv2.rectangle(image, (30, 125), (100, 144), (0, 0, 0), -1)
    cv2.rectangle(image, (30, 151), (180, 180), (0, 0, 0), -1)
    cv2.rectangle(image, (30, 230), (180, 279), (0, 0, 0), -1)
    _, png = cv2.imencode('.png', image)
    crops, _, _ = decode_and_segment(png.tobytes())
    assert len(crops) == 3


def test_rotated_upload_recovers_lines_and_indentation(monkeypatch):
    monkeypatch.setenv('CODESCRIBE_MOCK_OCR', '1')
    monkeypatch.setattr('app.main.recognize_alternatives', lambda crops: [['alternative'] * len(crops)])
    page = np.full((270, 600, 3), 255, dtype=np.uint8)
    for x, y, code in [(35, 55, 'value = 12'), (37, 130, 'if value > 2:'), (79, 205, 'print(value)')]:
        cv2.putText(page, code, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    matrix = cv2.getRotationMatrix2D((300, 135), 8, 1)
    rotated = cv2.warpAffine(page, matrix, (600, 270), borderValue=(255, 255, 255))
    _, png = cv2.imencode('.png', rotated)

    response = client.post('/api/process-image', files={'image': ('page.png', png.tobytes(), 'image/png')})

    assert response.status_code == 200
    result = response.json()
    assert abs(result['deskew_degrees'] + 8) <= 1
    assert [line['indent_level'] for line in result['lines']] == [0, 0, 1]
    assert [line['alternative_text'] for line in result['lines']] == ['alternative'] * 3
    assert [line['alternative_texts'] for line in result['lines']] == [['alternative']] * 3
    assert result['code'].splitlines()[-1].startswith('    # DEMO OCR')
    for line in result['lines']:
        assert 0 <= line['x'] < line['x'] + line['width'] <= 600
        assert 0 <= line['y'] < line['y'] + line['height'] <= 270
