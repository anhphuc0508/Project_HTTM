"""English/Vietnamese presentation helpers; never translate evidence or model inputs."""
import copy
import re
import unicodedata

CLASS_NAMES = {
    'vi': ['Không ghi nhận tiểu đường', 'Tiền tiểu đường', 'Từng mắc chỉ khi mang thai', 'Tiểu đường'],
    'en': ['No diabetes reported', 'Prediabetes', 'Diabetes only during pregnancy', 'Diabetes'],
}


def detect_language(text, fallback='vi'):
    """Use the current question only; short/ambiguous inputs use the UI language."""
    fallback = fallback if fallback in CLASS_NAMES else 'vi'
    text = unicodedata.normalize('NFC', text or '').lower()
    if re.match(r'^\s*(what|why|how|when|where|which|can|could|would|should|do|does|is|are|please|explain|tell|describe|hello|hi|thanks|thank you)\b', text):
        return 'en'
    words = re.findall(r'[^\W\d_]+', text, re.UNICODE)
    english = set('what why how when where which who is are does do can could should would explain tell describe please hello hi thanks thank symptoms causes risk factors treatment prevention prevent diagnose diabetes prediabetes insulin glucose blood sugar diet exercise i my have about the and for with this that it of in to'.split())
    vietnamese = set('tôi tao mình bạn mày bệnh tiểu đường tiền đái tháo là gì sao như nào có không thế hãy giải thích cho hỏi tôi bị ăn uống chào cảm ơn triệu chứng nguy cơ điều trị phòng ngừa toi minh ban benh tieu duong tien dai thao la gi sao nhu nao co khong the hay giai thich cho hoi bi an uong chao cam on trieu chung nguy dieu tri phong ngua'.split())
    en_score = sum(w in english for w in words)
    vi_score = sum(w in vietnamese for w in words)
    if en_score > vi_score:
        return 'en'
    if vi_score > en_score or any(ord(c) > 127 and c.isalpha() for c in text):
        return 'vi'
    return fallback


def translate(text, language='vi', **values):
    from config.translations import EN
    result = EN.get(text, text) if language == 'en' else text
    if language == 'en' and result == text and isinstance(text, str) and text.startswith('Mã hợp lệ: '):
        result = 'Allowed codes: ' + text[len('Mã hợp lệ: '):]
    return result.format(**values) if values else result


def class_name(class_id, language='vi'):
    return CLASS_NAMES[language if language in CLASS_NAMES else 'vi'][int(class_id)]


def localize_report(report, language):
    """Localize authored labels, rules and errors, keeping numerical results and sources."""
    report = copy.deepcopy(report)
    source_fields = {'evidence', 'supporting_evidence', 'sources', 'excerpt', 'text', 'title',
                     'publisher', 'source_file', 'query', 'question', 'graph_relations'}

    def walk(value):
        if isinstance(value, dict):
            return {k: v if k in source_fields else walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return translate(value, language) if isinstance(value, str) else value

    report = walk(report)
    prediction = report.get('prediction')
    if prediction:
        prediction['display_name'] = class_name(prediction['prediction'], language)
        for group in prediction['class_scores']:
            group['display_name'] = class_name(group['class_id'], language)
    explanation = report.get('explanation')
    if explanation and prediction:
        template = "MLP gán nhãn '{label}' (mã {code}) với điểm softmax {score:.3f}, cao nhất trong 4 nhóm. Đây là phân loại phục vụ học tập, không phải chẩn đoán hay xác suất nguy cơ cá nhân."
        summary = translate(template, language, label=prediction['display_name'],
                            code=prediction['prediction'], score=prediction['model_score'])
        explanation['summary'] = summary
        explanation['prediction_summary'] = summary
        for agent in report.get('agents', []):
            if agent['agent'] == 'ExplanationAgent':
                agent['payload']['summary'] = summary
                agent['payload']['prediction_summary'] = summary
    report['response_language'] = language
    return report
