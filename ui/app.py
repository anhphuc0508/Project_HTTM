"""Chatbot frontend; start both the API and UI with run_project.ps1."""
import copy
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from uuid import uuid4
from urllib.parse import quote
import streamlit as st
from ui.components import patient_inputs, format_value
from ui import chat_service
from config.language import translate, class_name, detect_language

st.session_state.setdefault('ui_language', 'vi')


def t(text, **values):
    return translate(text, st.session_state.ui_language, **values)


st.set_page_config(page_title=t('Diabetes · Trợ lý kiến thức'), page_icon='🌿', layout='wide', initial_sidebar_state='auto')
st.html('<style>' + Path(__file__).with_name('styles.css').read_text(encoding='utf-8') + '</style>')
KNOWLEDGE_MODE, ANALYSIS_MODE = ('knowledge', 'analysis')
MODE_LABELS = {'knowledge': t('Tra cứu có nguồn'), 'analysis': t('Phân tích chỉ số'), 'prediction': t('Dự đoán nhanh')}
AGENT_LABELS = {'PatientDataAgent': t('Kiểm tra đầu vào'), 'DLPredictionAgent': t('Dự đoán bằng model'), 'RuleBasedAgent': t('Kiểm tra bằng luật'), 'KnowledgeRetrievalAgent': t('Truy xuất kiến thức'), 'ExplanationAgent': t('Tổng hợp giải thích'), 'CoordinatorAgent': t('Điều phối'), 'MonitoringAgent': t('Ghi nhận thực thi')}
STATUS_LABELS = {'ok': t('Hoàn tất'), 'partial': t('Chưa đầy đủ'), 'rejected': t('Dữ liệu chưa hợp lệ'), 'error': t('Chưa hoàn tất'), 'skipped': t('Bỏ qua'), 'degraded': t('Cần xem lại')}

@st.cache_data(ttl=60)
def client_configuration():
    return chat_service.configuration()

def new_conversation():
    active = st.session_state.get('active_chat')
    sessions = st.session_state.setdefault('chat_sessions', {})
    if active in sessions and (not sessions[active]['messages']):
        return
    identifier = uuid4().hex
    sessions[identifier] = {'id': identifier, 'title': t('Cuộc trò chuyện mới'), 'messages': []}
    st.session_state.active_chat = identifier
    while len(sessions) > 12:
        sessions.pop(next(iter(sessions)))
    st.session_state.pop('pending_action', None)

def switch_conversation(identifier):
    st.session_state.active_chat = identifier
    st.session_state.pop('pending_action', None)

def delete_conversation():
    st.session_state.chat_sessions.pop(st.session_state.active_chat, None)
    remaining = list(st.session_state.chat_sessions)
    if remaining:
        st.session_state.active_chat = remaining[-1]
    else:
        st.session_state.pop('active_chat', None)
        new_conversation()
    st.session_state.pop('pending_action', None)

def queue_action(kind, prompt):
    st.session_state.pending_action = {'kind': kind, 'prompt': prompt}
    if kind == 'analysis':
        st.session_state.chat_mode = ANALYSIS_MODE
        st.session_state.selected_mode = ANALYSIS_MODE
    elif kind == 'knowledge':
        st.session_state.chat_mode = KNOWLEDGE_MODE
        st.session_state.selected_mode = KNOWLEDGE_MODE

def set_chat_mode():
    st.session_state.selected_mode = st.session_state.chat_mode

def reset_profile():
    st.session_state.patient_profile = copy.deepcopy(sample)
    for field in feature_schema:
        st.session_state[f'chat_profile_{st.session_state.ui_language}_{field}'] = sample[field]

def set_knowledge_option():
    st.session_state.analysis_knowledge = st.session_state.knowledge_enabled

def show_profile(features):
    st.dataframe([{t('Chỉ số'): t(spec['display_name']), t('Giá trị'): format_value(field, features.get(field), feature_schema, st.session_state.ui_language)} for field, spec in feature_schema.items()], hide_index=True, width='stretch')

def render_sidebar():
    with st.sidebar:
        st.html(t('<div class="sidebar-brand"><span class="brand-icon">✚</span><div>diabetes<span>TRỢ LÝ KIẾN THỨC</span></div></div>'))
        st.button(t('Cuộc trò chuyện mới'), icon=':material/add:', on_click=new_conversation, width='stretch', type='primary', key='new_chat')
        st.caption(t('CUỘC TRÒ CHUYỆN'))
        for identifier, conversation in reversed(list(st.session_state.chat_sessions.items())):
            title = conversation['title'] if conversation['messages'] else t('Cuộc trò chuyện mới')
            st.button(title, icon=':material/chat_bubble_outline:', key='conversation_' + identifier, width='stretch', type='secondary', disabled=identifier == st.session_state.active_chat, on_click=switch_conversation, args=(identifier,))
        st.divider()
        st.selectbox('Language / Ngôn ngữ', ['vi', 'en'], format_func=lambda code: {'vi': 'Tiếng Việt', 'en': 'English'}[code], key='ui_language')
        mode_names = {KNOWLEDGE_MODE: t('Hỏi kiến thức'), ANALYSIS_MODE: t('Phân tích chỉ số')}
        st.radio(t('Bạn muốn làm gì?'), [KNOWLEDGE_MODE, ANALYSIS_MODE],
                 format_func=mode_names.__getitem__, key='chat_mode', on_change=set_chat_mode)
        if st.session_state.chat_mode == KNOWLEDGE_MODE:
            st.caption(t('Hỏi kiến thức chung và đọc câu trả lời kèm tài liệu nguồn.'))
        else:
            st.caption(t('Dùng các chỉ số bên dưới để chạy model và hệ đa tác tử.'))
        with st.expander(t('Chỉ số dùng để dự đoán'), expanded=st.session_state.chat_mode == ANALYSIS_MODE):
            st.caption(t('Mẫu khảo sát công khai BRFSS 2023 từ bài 5. Các ô không biết có thể để trống.'))
            with st.form('patient_profile_form'):
                values = patient_inputs(st.session_state.patient_profile, 'chat_profile', feature_schema, st.session_state.ui_language)
                applied = st.form_submit_button(t('Áp dụng chỉ số'), width='stretch')
            if applied:
                st.session_state.patient_profile = copy.deepcopy(values)
                other_language = 'en' if st.session_state.ui_language == 'vi' else 'vi'
                for field in feature_schema:
                    st.session_state.pop(f'chat_profile_{other_language}_{field}', None)
                st.success(t('Đã áp dụng {p0} thông tin.', p0=len(feature_schema)))
            st.button(t('Khôi phục dữ liệu mẫu'), key='reset_profile', on_click=reset_profile, icon=':material/restart_alt:', width='stretch')
            st.caption(t('Cân nặng dùng pound, chiều cao dùng feet theo dataset. Nhóm tuổi dành cho người từ 18 tuổi.'))
            st.button(t('Dự đoán nhanh'), key='quick_prediction', width='stretch', on_click=queue_action, args=('prediction', t('Dự đoán với bộ chỉ số đã áp dụng.')))
        if st.session_state.chat_mode == ANALYSIS_MODE:
            if 'knowledge_enabled' not in st.session_state:
                st.session_state.knowledge_enabled = st.session_state.analysis_knowledge
            st.checkbox(t('Tra cứu thêm bằng chứng'), key='knowledge_enabled', on_change=set_knowledge_option)
            st.button(t('Phân tích chỉ số đã áp dụng'), key='analyze_profile', width='stretch', on_click=queue_action, args=('analysis', t('Phân tích bộ chỉ số đã áp dụng và giải thích kết quả.')))
        st.divider()
        conversation = st.session_state.chat_sessions[st.session_state.active_chat]
        st.download_button(t('Tải cuộc trò chuyện'), json.dumps(conversation, ensure_ascii=False, indent=2), file_name='diabetes_chat.json', mime='application/json', icon=':material/download:', width='stretch', disabled=not conversation['messages'], on_click='ignore')
        st.button(t('Xóa cuộc trò chuyện này'), key='delete_chat', width='stretch', icon=':material/delete_outline:', on_click=delete_conversation, disabled=not conversation['messages'])
        st.caption(t('Lịch sử chỉ giữ trong phiên trình duyệt hiện tại.'))

def render_sources(sources):
    if not sources:
        return
    with st.expander(t('Nguồn tham khảo · {p0} bằng chứng', p0=len(sources)), icon=':material/menu_book:'):
        for index, source in enumerate(sources, 1):
            st.markdown(f"**[{index}] {source['publisher']} — {source['title']}**")
            if source.get('page_number'):
                st.caption(t('{file} · Trang {page}', file=source.get('source_file') or t('Tài liệu PDF'), page=source['page_number']))
            for url in source.get('urls', []):
                if isinstance(url, str) and url.startswith('https://'):
                    safe_url = quote(url, safe=':/?&=#%')
                    st.markdown(t('[Đọc tài liệu gốc ↗]({p0})', p0=safe_url))
            st.write(source.get('text', ''))
            st.caption(t('Độ tương đồng truy xuất: {p0:.3f}', p0=source['score']))
            if index < len(sources):
                st.divider()

def render_prediction(prediction, identifier):
    with st.container(border=True, key='score_' + identifier):
        st.markdown(t('**Nhãn của MLP: ') + class_name(prediction['prediction'], st.session_state.ui_language) + '**')
        st.caption(t('Mã {p0} · Chọn nhóm có điểm softmax cao nhất', p0=prediction['prediction']))
        columns = st.columns(4)
        for column, group in zip(columns, prediction['class_scores']):
            column.metric(class_name(group['class_id'], st.session_state.ui_language), f"{group['score']:.3f}")
        st.caption(t('Điểm model chưa phải xác suất nguy cơ cá nhân đã hiệu chỉnh.'))
        if prediction.get('test_metrics'):
            with st.expander(t('Kết quả kiểm thử MLP')):
                metrics = prediction['test_metrics']
                st.write(t('Accuracy: {p0:.1%} · Macro-F1: {p1:.3f} · ROC-AUC trung bình 4 lớp: {p2:.3f}', p0=metrics['accuracy'], p1=metrics['f1'], p2=metrics['roc_auc']))
                st.caption(t('Hai nhóm tiền tiểu đường và chỉ mắc khi mang thai còn khó phân loại; xem báo cáo từng lớp khi đánh giá model.'))

def render_message(message):
    avatar = ':material/person:' if message['role'] == 'user' else ':material/ecg_heart:'
    with st.chat_message(message['role'], avatar=avatar):
        if message['role'] == 'assistant':
            st.caption('DIABETES · ' + MODE_LABELS.get(message['kind'], t('Trợ lý')))
        st.markdown(message['content'])
        if message.get('profile'):
            with st.expander(t('Chỉ số đã sử dụng')):
                show_profile(message['profile'])
        report = message.get('report')
        prediction = report.get('prediction') if report else message.get('prediction')
        if prediction:
            render_prediction(prediction, message['id'])
        if report:
            if report['status'] == 'ok':
                st.success(t('Đã hoàn tất phân tích và có bằng chứng tham khảo.'), icon=':material/check_circle:')
            elif report['status'] == 'rejected':
                for error in report['validation_errors']:
                    st.error(f"{error.get('field', t('Dữ liệu'))}: {error['message']}")
            else:
                st.warning(t('Một số bước chưa hoàn tất. Xem chi tiết xử lý để biết phần còn thiếu.'))
            flags = report.get('rules', {}).get('flags', [])
            if flags:
                with st.expander(t('Những điểm cần lưu ý'), icon=':material/info:'):
                    for flag in flags:
                        st.markdown('- ' + flag['message'])
        render_sources(message.get('sources', []))
        if report:
            with st.expander(t('Cách hệ thống xử lý'), icon=':material/account_tree:'):
                st.dataframe([{t('Bước'): AGENT_LABELS.get(item['agent'], item['agent']), t('Trạng thái'): STATUS_LABELS.get(item['status'], item['status']), t('Thời gian (ms)'): item['duration_ms']} for item in report['agents']], hide_index=True, width='stretch')
                st.caption(t('Mã báo cáo: {p0} · {p1:.0f} ms', p0=report['request_id'], p1=report['duration_ms']))
                if not report['audit']['recorded']:
                    st.warning(t('Chưa ghi được nhật ký thực thi của lượt này.'))
                st.download_button(t('Tải báo cáo JSON'), json.dumps(report, ensure_ascii=False, indent=2), file_name=report['request_id'] + '.json', mime='application/json', key='report_' + message['id'], on_click='ignore')
        if message.get('error'):
            st.caption(t('Bạn có thể gửi lại câu hỏi để thử lại.'))

def render_welcome():
    st.html(t('<div class="welcome"><div class="welcome-mark">✚</div><div class="eyebrow">MỘT NƠI ĐỂ HỎI VÀ HIỂU</div><h1>Bạn muốn tìm hiểu gì<br>về tiểu đường?</h1><p>Hỏi bằng lời của bạn. Tra cứu kiến thức có nguồn,<br class="desktop-break"> hoặc khám phá kết quả dự đoán từ các chỉ số.</p></div>'))
    with st.container(key='starter_prompts'):
        columns = st.columns(3)
        with columns[0]:
            st.button(t('Dấu hiệu thường gặp'), icon=':material/stethoscope:', width='stretch', key='suggest_symptoms', on_click=queue_action, args=('knowledge', t('Theo WHO, triệu chứng thường gặp của bệnh đái tháo đường là gì?')))
        with columns[1]:
            st.button(t('Ăn uống cùng tiểu đường'), icon=':material/nutrition:', width='stretch', key='suggest_food', on_click=queue_action, args=('knowledge', t('Người bị tiểu đường có ăn được đu đủ không và cần lưu ý điều gì?')))
        with columns[2]:
            st.button(t('Thử phân tích chỉ số'), icon=':material/monitor_heart:', width='stretch', key='suggest_analysis', on_click=queue_action, args=('analysis', t('Phân tích bộ chỉ số đang áp dụng và giải thích kết quả.')))
    st.html(t('<div class="source-note">KIẾN THỨC TỪ <span>WHO</span><i>·</i><span>Long Châu</span><i>·</i><span>MLP · BRFSS 2023</span></div>'))

def process_action(action, conversation):
    kind, prompt = (action['kind'], action['prompt'].strip())
    if not prompt:
        return
    if len(prompt) > 2000:
        st.warning(t('Câu hỏi tối đa 2.000 ký tự. Hãy rút gọn rồi gửi lại.'))
        return
    messages = conversation['messages']
    history = list(messages)
    profile = copy.deepcopy(st.session_state.patient_profile)
    user_message = {'id': uuid4().hex, 'role': 'user', 'kind': kind, 'content': prompt, 'created_at': datetime.now(timezone.utc).isoformat()}
    if kind in ('analysis', 'prediction'):
        user_message['profile'] = profile
    messages.append(user_message)
    if len(messages) == 1:
        conversation['title'] = ' '.join(prompt.split())[:42]
    render_message(user_message)
    labels = {'knowledge': t('Đang tìm bằng chứng và soạn câu trả lời…'), 'analysis': t('Đang kiểm tra chỉ số và tổng hợp kết quả…'), 'prediction': t('Đang chạy mô hình dự đoán…')}
    with st.chat_message('assistant', avatar=':material/ecg_heart:'):
        with st.spinner(labels[kind]):
            try:
                if kind == 'knowledge':
                    result = chat_service.knowledge_reply(prompt, history, ui_language=st.session_state.ui_language)
                elif kind == 'analysis':
                    result = chat_service.analysis_reply(prompt, profile, st.session_state.analysis_knowledge, ui_language=st.session_state.ui_language)
                elif kind == 'prediction':
                    result = chat_service.prediction_reply(profile, language=st.session_state.ui_language)
            except chat_service.BackendUnavailable:
                result = chat_service.failed_reply(kind, backend_unavailable=True, language=detect_language(prompt, st.session_state.ui_language))
            except Exception:
                result = chat_service.failed_reply(kind, language=detect_language(prompt, st.session_state.ui_language))
    if result.get('error'):
        user_message['error'] = True
    messages.append(result)
    st.rerun()
try:
    configuration = client_configuration()
    sample, feature_schema = (configuration['sample_patient'], configuration['feature_schema'])
except Exception:
    st.error(t('Chưa kết nối được máy chủ xử lý. Hãy chạy project/run_project.ps1 để mở cả backend và web.'))
    st.stop()
if st.session_state.get('profile_schema_version') != configuration['schema_version']:
    st.session_state.patient_profile = copy.deepcopy(sample)
    st.session_state.profile_schema_version = configuration['schema_version']
    st.session_state.chat_sessions = {}
    st.session_state.pop('active_chat', None)
    for field in feature_schema:
        st.session_state.pop('chat_profile_' + field, None)
        for language in ('vi', 'en'):
            st.session_state.pop(f'chat_profile_{language}_{field}', None)
if st.session_state.get('selected_mode') not in (KNOWLEDGE_MODE, ANALYSIS_MODE):
    st.session_state.selected_mode = st.session_state.get('chat_mode', KNOWLEDGE_MODE)
    if st.session_state.selected_mode not in (KNOWLEDGE_MODE, ANALYSIS_MODE):
        st.session_state.selected_mode = KNOWLEDGE_MODE
st.session_state.chat_mode = st.session_state.selected_mode
st.session_state.setdefault('analysis_knowledge', True)
if not st.session_state.get('active_chat'):
    new_conversation()
render_sidebar()
conversation = st.session_state.chat_sessions[st.session_state.active_chat]
st.html(t('<div class="chat-header"><div class="header-name">diabetes <span>/ Trợ lý</span></div><span class="header-tag">WHO &amp; Long Châu</span></div>'))
if conversation['messages']:
    st.html('<div class="conversation-title">' + escape(conversation['title']) + '</div>')
else:
    render_welcome()
for stored_message in conversation['messages']:
    render_message(stored_message)
st.html(t('<div class="chat-footnote">Dùng cho học tập · Không thay thế chẩn đoán y khoa. Nhập số đo ở thanh bên, chỉ gửi câu hỏi kiến thức chung trong chat.</div>'))
placeholder = t('Hỏi về tiểu đường, dinh dưỡng, yếu tố nguy cơ…') if st.session_state.chat_mode == KNOWLEDGE_MODE else t('Bạn muốn tìm hiểu gì thêm khi phân tích bộ chỉ số đã áp dụng?')
prompt = st.chat_input(placeholder, key='chat_input', max_chars=2000)
action = st.session_state.pop('pending_action', None)
if prompt:
    action = {'kind': 'knowledge' if st.session_state.chat_mode == KNOWLEDGE_MODE else 'analysis', 'prompt': prompt}
if action:
    process_action(action, conversation)
