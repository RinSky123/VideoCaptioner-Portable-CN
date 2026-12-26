"""字幕检查：独立草稿与基于原始行号的问题分类。"""
import hashlib
import json
import os
from pathlib import Path

from PyQt5.QtCore import QIODevice, QSaveFile

from videocaptioner.config import APPDATA_PATH
from videocaptioner.core.asr.asr_data import ASRDataSeg
from videocaptioner.core.utils.text_utils import count_words


def issue_rows(segments, limit):
    overlap, long, blank, duration = set(), set(), set(), set()
    # 即使手工调整时间后未排序，也要检查嵌套字幕，且不改动原顺序。
    furthest = None
    for i in sorted(range(len(segments)), key=lambda row: segments[row].start_time):
        seg = segments[i]
        if count_words(seg.text or '') > limit:
            long.add(i)
        if not (seg.text or '').strip():
            blank.add(i)
        span = seg.end_time - seg.start_time
        if not 300 <= span <= 10000:
            duration.add(i)
        if span <= 0:
            continue
        if furthest is not None and seg.start_time < segments[furthest].end_time:
            overlap.update((i, furthest))
        if furthest is None or seg.end_time > segments[furthest].end_time:
            furthest = i
    return overlap, long, blank, duration


class InspectorDraft:
    def __init__(self, subtitle, media):
        source = subtitle or media
        key = os.path.normcase(os.path.abspath(source)) if source else 'untitled'
        key = ('subtitle:' if subtitle else 'media:') + key
        self.path = APPDATA_PATH / 'inspector_drafts' / (hashlib.sha256(key.encode()).hexdigest() + '.json')
        self.source = Path(subtitle) if subtitle else None
        self.base = self.fingerprint()

    def fingerprint(self):
        if self.source:
            try:
                return hashlib.sha256(self.source.read_bytes()).hexdigest()
            except OSError:
                return 'unavailable'
        return None

    def write(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps({'base': self.base, 'rows': state}, ensure_ascii=False).encode()
        file = QSaveFile(str(self.path))
        if not file.open(QIODevice.WriteOnly) or file.write(data) != len(data) or not file.commit():
            raise OSError(file.errorString())

    def read(self):
        if not self.path.is_file():
            return None
        data = json.loads(self.path.read_text(encoding='utf-8'))
        rows = data['rows']
        if rows is None:  # 已保存或用户明确放弃
            return None
        if not isinstance(rows, list):
            raise ValueError('字幕草稿格式无效')
        restored = []
        for text, translated, start, end in rows:
            if not (isinstance(text, str) and isinstance(translated, (str, type(None)))
                    and type(start) is int and type(end) is int):
                raise ValueError('字幕草稿行格式无效')
            restored.append(ASRDataSeg(text, start, end, translated or ''))
        return data['base'], restored

    def clear(self):
        if self.path.exists():
            self.write(None)
