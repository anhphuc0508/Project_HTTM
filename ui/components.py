"""Render BRFSS fields from the backend's public schema."""
import streamlit as st
from config.language import translate


def format_value(name, value, schema, language='vi'):
    if value is None:
        return translate("Không biết / không áp dụng", language)
    label = schema[name].get("option_labels", {}).get(str(int(value)) if float(value).is_integer() else str(value), str(value))
    return translate(label, language)


def patient_inputs(sample, prefix, schema, language='vi'):
    values = {}
    preferred = [schema[name]["group"] for name in ("SEX", "GEN_HLTH", "HIGH_BP", "EDUCATION_LEVEL") if name in schema]
    groups = list(dict.fromkeys(preferred + [spec["group"] for spec in schema.values()]))
    labels = {"Thông tin cơ bản": "Cơ bản", "Sức khỏe và sinh hoạt": "Sức khỏe",
              "Tiền sử và thuốc đang dùng": "Tiền sử", "Hoàn cảnh và chăm sóc sức khỏe": "Bổ sung"}
    tabs = st.tabs([translate(labels.get(group, group), language) for group in groups])
    for tab, group in zip(tabs, groups):
        with tab:
            fields = {name: spec for name, spec in schema.items() if spec["group"] == group}
            suffix = 'fields' if language == 'en' else 'thông tin'
            st.caption(f"{translate(group, language)} · {len(fields)} {suffix}")
            for name, spec in fields.items():
                widget_key = f"{prefix}_{language}_{name}"
                current = st.session_state.get(widget_key, sample[name])
                if spec["kind"] == "category":
                    options = [None] + spec["values"]
                    values[name] = st.selectbox(translate(spec["display_name"], language), options,
                        index=options.index(current), key=widget_key,
                        format_func=lambda value, field=name: format_value(field, value, schema, language))
                else:
                    integer = spec.get("integer", False)
                    default = None if current is None else int(current) if integer else float(current)
                    values[name] = st.number_input(translate(spec["display_name"], language), value=default,
                        min_value=int(spec.get("min", 0)) if integer else float(spec.get("min", 0)),
                        max_value=(int(spec["max"]) if integer else float(spec["max"])) if "max" in spec else None,
                        step=1 if integer else 0.1, key=widget_key,
                        help=translate("Để trống nếu không biết hoặc không áp dụng.", language))
    return values
