import os
import re
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from app.schemas.models import AnalyzeRequest, ImageResponse, OCRLine, SyntaxResult
from app.services.syntax import analyze_python
from app.services.image_processing import decode_and_segment, indent_levels
from app.services.ocr import recognize, recognize_alternatives
from app.services.code_transcription import choose_line, line_parses

app=FastAPI(title='CodeScribe API',version='0.1.0')
origins=os.getenv('CODESCRIBE_ALLOWED_ORIGINS','http://localhost:5173').split(',')
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST'],allow_headers=['*'])

@app.get('/api/health')
def health():
    mode = 'paddle' if os.getenv('CODESCRIBE_PADDLE_MODEL') else 'trocr'
    return {
        'status':'ok',
        'ocr_mode':'mock' if os.getenv('CODESCRIBE_MOCK_OCR')=='1' else mode,
        'layout_mode':'hybrid' if os.getenv('CODESCRIBE_TEXT_DETECTOR') else 'projection',
    }

@app.post('/api/analyze',response_model=SyntaxResult)
def analyze(payload: AnalyzeRequest):
    return analyze_python(payload.code)

@app.post('/api/process-image',response_model=ImageResponse)
async def process_image(image: UploadFile=File(...)):
    if image.content_type not in ('image/png','image/jpeg','image/webp'):
        raise HTTPException(status_code=415,detail='Gunakan PNG, JPG atau WebP')
    data=await image.read(8_000_001)
    if len(data)>8_000_000:
        raise HTTPException(status_code=413,detail='Maksimum 8 MB')
    try:
        crops,warnings,rotation=await run_in_threadpool(decode_and_segment, data)
        levels=indent_levels(crops)
        recognized, raw = await run_in_threadpool(recognize, crops, levels)
        alternatives = await run_in_threadpool(recognize_alternatives, crops)
        directories = [path.strip() for path in os.getenv('CODESCRIBE_PADDLE_ALTERNATIVE', '').split(';') if path.strip()]
        text_model = os.getenv('CODESCRIBE_PADDLE_TEXT_MODEL')
        if text_model and text_model in directories and os.getenv('CODESCRIBE_PADDLE_MODEL') and alternatives:
            text_readings = alternatives[directories.index(text_model)]
            for index, text in enumerate(recognized):
                if not re.search(r'\d', text + text_readings[index]):
                    recognized[index] = text_readings[index]
        for index, text in enumerate(recognized):
            opens_block = index + 1 < len(levels) and levels[index + 1] > levels[index]
            if not line_parses(text, opens_block):
                recognized[index] = choose_line(text, [option[index] for option in alternatives], opens_block)
        if os.getenv('CODESCRIBE_MOCK_OCR')=='1':
            warnings.append('DEMO MODE: teks OCR adalah placeholder')
        code='\n'.join(('    '*level)+txt for txt,level in zip(recognized,levels))
        parsed=analyze_python(code)
        lines = []
        for number, (crop, text, original, level) in enumerate(zip(crops, recognized, raw, levels), start=1):
            x, y, width, height = crop.source_box or (crop.x, crop.y, crop.width, crop.height)
            choices = list(dict.fromkeys(option[number - 1] for option in alternatives if option[number - 1]))
            alternative = choices[0] if choices else None
            lines.append(OCRLine(line_number=number,text=text,raw_text=original,alternative_text=alternative,alternative_texts=choices,x=x,y=y,width=width,height=height,indent_level=level))
        return ImageResponse(code=code,lines=lines,syntax=parsed,warnings=warnings,deskew_degrees=rotation)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503,detail=str(exc)) from exc
